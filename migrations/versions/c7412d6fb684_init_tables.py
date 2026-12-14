"""init_tables

Revision ID: c7412d6fb684
Revises: 
Create Date: 2026-12-14 10:09:53.550155

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = 'c7412d6fb684'
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

INGESTION_STATUS_ENUM = sa.Enum(
    'PENDING',
    'PARSED',
    'CHUNKS_STORED',
    'VECTORS_UPSERTED',
    'INDEXED',
    'FAILED',
    name='ingestion_status',
    native_enum=True,
)


def upgrade() -> None:
    """Create initial documents and chunk_store tables with constraints and indexes."""
    op.create_table(
        'documents',
        sa.Column('id', sa.UUID(), nullable=False),
        sa.Column('filename', sa.String(length=512), nullable=False),
        sa.Column('sha256_hash', sa.String(length=64), nullable=False),
        sa.Column('department', sa.String(length=100), nullable=False),
        sa.Column('file_type', sa.String(length=20), nullable=False),
        sa.Column('file_size', sa.Integer(), nullable=False),
        sa.Column('status', INGESTION_STATUS_ENUM, nullable=False),
        sa.Column('chunk_count', sa.Integer(), nullable=False),
        sa.Column('embedding_model', sa.String(length=128), nullable=False),
        sa.Column('error_message', sa.Text(), nullable=True),
        sa.Column(
            'created_at',
            sa.DateTime(timezone=True),
            server_default=sa.text('now()'),
            nullable=False,
        ),
        sa.Column(
            'updated_at',
            sa.DateTime(timezone=True),
            server_default=sa.text('now()'),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint('id', name=op.f('pk_documents')),
        sa.UniqueConstraint('sha256_hash', 'department', name='uq_documents_sha256_department'),
    )
    op.create_index(op.f('ix_documents_department'), 'documents', ['department'], unique=False)
    op.create_index(
        'ix_documents_department_status',
        'documents',
        ['department', 'status'],
        unique=False,
    )

    op.create_table(
        'chunk_store',
        sa.Column('id', sa.UUID(), nullable=False),
        sa.Column('document_id', sa.UUID(), nullable=False),
        sa.Column('chunk_uid', sa.String(length=128), nullable=False),
        sa.Column('chunk_index', sa.Integer(), nullable=False),
        sa.Column('raw_text', sa.Text(), nullable=False),
        sa.Column('page_number', sa.Integer(), nullable=True),
        sa.Column('section_title', sa.String(length=512), nullable=True),
        sa.Column(
            'metadata_json',
            sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), 'postgresql'),
            nullable=False,
        ),
        sa.Column('department', sa.String(length=100), nullable=False),
        sa.Column(
            'created_at',
            sa.DateTime(timezone=True),
            server_default=sa.text('now()'),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ['document_id'],
            ['documents.id'],
            name=op.f('fk_chunk_store_document_id_documents'),
            ondelete='CASCADE',
        ),
        sa.PrimaryKeyConstraint('id', name=op.f('pk_chunk_store')),
        sa.UniqueConstraint('chunk_uid', name=op.f('uq_chunk_store_chunk_uid')),
        sa.UniqueConstraint('document_id', 'chunk_index', name='uq_chunk_store_document_index'),
    )
    op.create_index(op.f('ix_chunk_store_department'), 'chunk_store', ['department'], unique=False)
    op.create_index(
        'ix_chunk_store_department_document',
        'chunk_store',
        ['department', 'document_id'],
        unique=False,
    )
    op.create_index(
        op.f('ix_chunk_store_document_id'),
        'chunk_store',
        ['document_id'],
        unique=False,
    )


def downgrade() -> None:
    """Drop initial chunk_store and documents tables and ingestion_status enum."""
    op.drop_index(op.f('ix_chunk_store_document_id'), table_name='chunk_store')
    op.drop_index('ix_chunk_store_department_document', table_name='chunk_store')
    op.drop_index(op.f('ix_chunk_store_department'), table_name='chunk_store')
    op.drop_table('chunk_store')

    op.drop_index('ix_documents_department_status', table_name='documents')
    op.drop_index(op.f('ix_documents_department'), table_name='documents')
    op.drop_table('documents')

    INGESTION_STATUS_ENUM.drop(op.get_bind(), checkfirst=True)
