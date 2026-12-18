"""Run online and SQL-only migrations against DATABASE_URL."""

import os

from alembic import context
from sqlalchemy import create_engine, make_url, pool

from app.db.models import Base, UTCDateTime


def render_item(kind, obj, autogen_context):
    # Generated revisions should not depend on the runtime datetime adapter.
    if kind == "type" and isinstance(obj, UTCDateTime):
        return "sa.DateTime(timezone=True)"
    return False


url = make_url(os.environ["DATABASE_URL"])
if url.drivername == "postgresql":
    url = url.set(drivername="postgresql+psycopg")

options = {"target_metadata": Base.metadata, "render_item": render_item}

if context.is_offline_mode():
    context.configure(url=url, literal_binds=True, **options)
    with context.begin_transaction():
        context.run_migrations()
else:
    engine = create_engine(url, poolclass=pool.NullPool)
    with engine.connect() as connection:
        context.configure(connection=connection, **options)
        with context.begin_transaction():
            context.run_migrations()
