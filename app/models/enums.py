from enum import StrEnum


class ModelTask(StrEnum):
    TEXT_CLASSIFICATION = "text-classification"


class ModelStatus(StrEnum):
    REGISTERED = "registered"
    ACTIVE = "active"
    ARCHIVED = "archived"


class DocumentSource(StrEnum):
    UPLOAD = "upload"
    TEXT = "text"


class DocumentStatus(StrEnum):
    PROCESSING = "processing"
    INDEXED = "indexed"
    FAILED = "failed"


class MessageRole(StrEnum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"
