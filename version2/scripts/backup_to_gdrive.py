"""Backup all generated code, Markdown files, results, and reports to Google Drive folder CreditCardAnomalyDetection_G140A004."""
from __future__ import annotations

import mimetypes
import os
import sys
from pathlib import Path

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

SCOPES = ["https://www.googleapis.com/auth/drive.file"]
PROJECT_ROOT = Path(__file__).resolve().parent.parent
TARGET_FOLDER_NAME = "CreditCardAnomalyDetection_G140A004"

# Files/folders to back up (excludes huge raw creditcard.csv and caches)
EXCLUDE_DIRS = {".git", "__pycache__", ".numba_cache", "catboost_info", ".venv", "venv", "node_modules"}
EXCLUDE_FILES = {"creditcard.csv", "credentials.json", "token.json"}


def authenticate(creds_path: Path, token_path: Path):
    creds = None
    if token_path.exists():
        creds = Credentials.from_authorized_user_file(str(token_path), SCOPES)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            if not creds_path.exists():
                raise FileNotFoundError(
                    f"Missing Google OAuth client file: {creds_path}. "
                    "Download OAuth Desktop client JSON from Google Cloud Console and save as credentials.json."
                )
            flow = InstalledAppFlow.from_client_secrets_file(str(creds_path), SCOPES)
            creds = flow.run_local_server(port=0)
        token_path.write_text(creds.to_json(), encoding="utf-8")
    return build("drive", "v3", credentials=creds)


def get_or_create_folder(service, name: str, parent_id: str | None = None) -> str:
    q = f"name = '{name}' and mimeType = 'application/vnd.google-apps.folder' and trashed = false"
    if parent_id:
        q += f" and '{parent_id}' in parents"
    resp = service.files().list(q=q, spaces="drive", fields="files(id, name)").execute()
    files = resp.get("files", [])
    if files:
        return files[0]["id"]
    meta = {"name": name, "mimeType": "application/vnd.google-apps.folder"}
    if parent_id:
        meta["parents"] = [parent_id]
    created = service.files().create(body=meta, fields="id").execute()
    return created["id"]


def upload_file(service, local_path: Path, parent_id: str):
    mime_type, _ = mimetypes.guess_type(str(local_path))
    mime_type = mime_type or "application/octet-stream"
    media = MediaFileUpload(str(local_path), mimetype=mime_type, resumable=True)

    q = f"name = '{local_path.name}' and '{parent_id}' in parents and trashed = false"
    existing = service.files().list(q=q, fields="files(id)").execute().get("files", [])
    if existing:
        service.files().update(fileId=existing[0]["id"], media_body=media).execute()
    else:
        meta = {"name": local_path.name, "parents": [parent_id]}
        service.files().create(body=meta, media_body=media, fields="id").execute()


def main():
    creds_path = Path(os.environ.get("GDRIVE_CREDENTIALS", PROJECT_ROOT / "credentials.json"))
    token_path = Path(os.environ.get("GDRIVE_TOKEN", PROJECT_ROOT / "token.json"))
    service = authenticate(creds_path, token_path)
    root_folder_id = get_or_create_folder(service, TARGET_FOLDER_NAME)
    print(f"Target Google Drive folder '{TARGET_FOLDER_NAME}' ready (id={root_folder_id})")

    folder_cache = {Path("."): root_folder_id}
    uploaded = 0
    for path in sorted(PROJECT_ROOT.rglob("*")):
        rel = path.relative_to(PROJECT_ROOT)
        if any(part in EXCLUDE_DIRS for part in rel.parts):
            continue
        if path.is_dir():
            continue
        if path.name in EXCLUDE_FILES or path.suffix in {".joblib", ".npz"}:
            continue

        parent_rel = rel.parent
        # Ensure nested folders exist in Drive
        cur_rel = Path(".")
        cur_id = root_folder_id
        for part in parent_rel.parts:
            cur_rel = cur_rel / part
            if cur_rel not in folder_cache:
                folder_cache[cur_rel] = get_or_create_folder(service, part, cur_id)
            cur_id = folder_cache[cur_rel]

        upload_file(service, path, cur_id)
        uploaded += 1
        print(f"  [{uploaded:2d}] Uploaded {rel}")

    print(f"\nBackup complete: {uploaded} files synced to Google Drive folder '{TARGET_FOLDER_NAME}'.")


if __name__ == "__main__":
    main()
