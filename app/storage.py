"""Content-addressed files. A database link is published only after upload."""

from __future__ import annotations

import hashlib
import os
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

from app.config import Storage
from app.protocol import encode, sha, verify


class Artifacts:
    def __init__(self, config: Storage):
        self.config = config
        self.s3 = None
        if config.driver == "minio":
            self.s3 = boto3.client(
                "s3",
                endpoint_url=config.endpoint,
                region_name="us-east-1",
                aws_access_key_id=os.environ["MINIO_ACCESS_KEY"],
                aws_secret_access_key=os.environ["MINIO_SECRET_KEY"],
                config=Config(
                    connect_timeout=5,
                    read_timeout=90,
                    retries={"max_attempts": 3},
                    signature_version="s3v4",
                    s3={"addressing_style": "path"},
                ),
            )

    def initialize(self) -> None:
        if self.s3 is None:
            self.config.root.mkdir(parents=True, exist_ok=True)
            return
        try:
            self.s3.head_bucket(Bucket=self.config.bucket)
        except ClientError as e:
            if e.response["ResponseMetadata"]["HTTPStatusCode"] != 404:
                raise
            self.s3.create_bucket(Bucket=self.config.bucket)

    def put(self, prefix: str, source: Path) -> str:
        checksum = sha(source)
        key = f"v1/{prefix}/{checksum}{source.suffix}"
        if self.s3 is None:
            target = self.config.root / key
            target.parent.mkdir(parents=True, exist_ok=True)
            self._copy(source, target, checksum)
        else:
            self.s3.upload_file(
                str(source), self.config.bucket, key, ExtraArgs={"Metadata": {"sha256": checksum}}
            )
            # A multipart ETag is not a SHA256. Verify the stored bytes, not just
            # the user-supplied metadata, before committing references in SQL.
            info = self.s3.get_object(Bucket=self.config.bucket, Key=key)
            actual = hashlib.sha256()
            with info["Body"] as stream:
                while chunk := stream.read(2**20):
                    actual.update(chunk)
            if actual.hexdigest() != checksum or info["Metadata"]["sha256"] != checksum:
                raise OSError("Incomplete S3 upload")
        return key

    def json(self, prefix: str, data: object) -> str:
        with NamedTemporaryFile(suffix=".json") as tmp:
            tmp.write(encode(data))
            tmp.flush()
            return self.put(prefix, Path(tmp.name))

    @staticmethod
    def _copy(source: Path, dest: Path, checksum: str) -> None:
        with NamedTemporaryFile(dir=dest.parent, delete_on_close=False) as tmp:
            tmp.close()
            shutil.copyfile(source, tmp.name)
            verify(Path(tmp.name), checksum)
            os.replace(tmp.name, dest)

    def fetch(self, key: str, dest: Path, expected: str | None = None) -> Path:
        checksum = Path(key).stem
        if expected is not None and expected != checksum:
            raise ValueError("Inconsistent artifact reference")
        if self.s3 is None:
            self._copy(self.config.root / key, dest, checksum)
        else:
            with NamedTemporaryFile(dir=dest.parent, delete_on_close=False) as tmp:
                tmp.close()
                self.s3.download_file(self.config.bucket, key, tmp.name)
                verify(Path(tmp.name), checksum)
                os.replace(tmp.name, dest)
        return dest
