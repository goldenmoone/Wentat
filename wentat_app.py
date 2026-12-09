from __future__ import annotations

import hashlib
import html
import json
import logging
import re
import sys
from uuid import uuid4
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator

from PySide6.QtCore import QPoint, QObject, QRunnable, QSize, Qt, QThreadPool, Signal, QUrl
from PySide6.QtGui import QColor, QFont, QIcon, QKeyEvent, QPainter, QPixmap, QPolygon, QTextDocument, QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpacerItem,
    QSplitter,
    QTextEdit,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from agent_main import get_answer, get_data_prompt, get_llm_response, get_system_prompt
from utils import generate_basic_schema, load_data, load_saved_schema


APP_DIR = Path(__file__).resolve().parent
SESSIONS_DIR = APP_DIR / "sessions"
DATA_FILTER = (
    "Data files (*.csv *.xlsx *.xls *.txt *.sas7bdat);;"
    "CSV files (*.csv);;"
    "Excel files (*.xlsx *.xls);;"
    "Text files (*.txt);;"
    "SAS files (*.sas7bdat);;"
    "All files (*)"
)
logger = logging.getLogger(__name__)


def media_icon(symbol: str) -> QIcon:
    pixmap = QPixmap(24, 24)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing)
    painter.setPen(Qt.NoPen)
    painter.setBrush(QColor("#FFFFFF"))
    if symbol == "pause":
        painter.drawRoundedRect(6, 4, 4, 16, 1, 1)
        painter.drawRoundedRect(14, 4, 4, 16, 1, 1)
    else:
        painter.drawPolygon(
            QPolygon([QPoint(7, 4), QPoint(19, 12), QPoint(7, 20)])
        )
    painter.end()

    icon = QIcon()
    for mode in (
        QIcon.Mode.Normal,
        QIcon.Mode.Disabled,
        QIcon.Mode.Active,
        QIcon.Mode.Selected,
    ):
        icon.addPixmap(pixmap, mode, QIcon.State.Off)
    return icon


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[logging.StreamHandler()],
        force=True,
    )


def _message_as_dict(message: dict[str, Any] | Any) -> dict[str, Any]:
    if isinstance(message, dict):
        return message
    if hasattr(message, "model_dump"):
        return message.model_dump(mode="json", exclude_none=True)
    raise TypeError(f"Unsupported message type: {type(message).__name__}")


_CHAT_MATH = re.compile(
    r"(?P<code>\x60{3,}[\s\S]*?\x60{3,}|~~~[\s\S]*?~~~|\x60+[^\n]*?\x60+)"
    r"|(?<!\\)(?:\$\$(?P<display>[\s\S]+?)\$\$|\\\[(?P<bracket>[\s\S]+?)\\\]"
    r"|\\\((?P<paren>[^\n]+?)\\\)|\$(?![\s$])(?P<inline>[^$\n]+?)(?<![\s\\])\$(?![\d$]))"
)


def _chat_markdown_html(text: str) -> str:
    equations = {}
    symbols = {
        "alpha": "α", "beta": "β", "mu": "μ", "sigma": "σ", "theta": "θ",
        "rho": "ρ", "pi": "π", "le": "≤", "leq": "≤", "ge": "≥", "geq": "≥",
        "ne": "≠", "neq": "≠", "times": "×", "pm": "±", "approx": "≈",
    }

    def protect(match: re.Match) -> str:
        if match.group("code") is not None:
            return match.group()
        equation = match.group(match.lastgroup).strip()
        equation = re.sub(r"\\([A-Za-z]+)", lambda m: symbols.get(m[1], m[0]), equation)
        script = r"(?:\{([^{}]+)\}|([A-Za-z0-9α-ω]))"
        token = re.compile(r"([_^])" + script + r"|([A-Za-zα-ω])|([^_^A-Za-zα-ω]+|.)")
        parts = []
        for item in token.finditer(equation):
            if item[1]:
                tag = "sub" if item[1] == "_" else "sup"
                parts.append(f"<{tag}>{html.escape(item[2] or item[3])}</{tag}>")
            elif item[4]:
                parts.append(f"<i>{item[4]}</i>")
            else:
                parts.append(html.escape(item[5]))
        key = f"WENTATMATH{uuid4().hex}"
        equations[key] = f'<span style="font-family: serif;">{"".join(parts)}</span>'
        return key

    document = QTextDocument()
    document.setMarkdown(_CHAT_MATH.sub(protect, text))
    rendered = document.toHtml()
    # Let the chat label set the body size; keep heading styles intact.
    rendered = re.sub(r"(<body\b[^>]*?)font-size:[^;\"<>]+;", r"\1", rendered, count=1)
    for key, equation in equations.items():
        rendered = rendered.replace(key, equation)
    return rendered


def _message_value(message: dict[str, Any] | Any, key: str, default=None):
    if isinstance(message, dict):
        return message.get(key, default)
    return getattr(message, key, default)


@contextmanager
def session_log(log_path: Path) -> Iterator[None]:
    handler = logging.FileHandler(log_path, encoding="utf-8")
    handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    )
    root_logger = logging.getLogger()
    root_logger.addHandler(handler)
    try:
        yield
    finally:
        root_logger.removeHandler(handler)
        handler.close()


class ConversationSession:
    def __init__(self, session_id: str, session_dir: Path, work_dir: Path) -> None:
        self.session_id = session_id
        self.session_dir = session_dir
        self.work_dir = work_dir
        self.messages: list[dict[str, Any] | Any] = []
        self.qa_history = ""
        self.datasets: list[dict[str, str]] = []
        self.generated_files_by_message: dict[str, list[str]] = {}

    @property
    def name(self) -> str:
        return self.work_dir.name or str(self.work_dir)

    @property
    def metadata_path(self) -> Path:
        return self.session_dir / "session.json"

    @property
    def messages_path(self) -> Path:
        return self.session_dir / "messages.json"

    @property
    def history_path(self) -> Path:
        return self.session_dir / "qa_history.txt"

    @property
    def log_path(self) -> Path:
        return self.session_dir / "wentat.log"

    @classmethod
    def create(
        cls,
        session_id: str,
        session_dir: Path,
        work_dir: str | Path,
    ) -> "ConversationSession":
        resolved = Path(work_dir).expanduser().resolve()
        if not resolved.is_dir():
            raise NotADirectoryError(f"Directory does not exist: {resolved}")
        session_dir.mkdir(parents=True, exist_ok=True)
        (resolved / "charts").mkdir(exist_ok=True)
        (resolved / "datasets").mkdir(exist_ok=True)

        session = cls(session_id, session_dir, resolved)
        system_prompt = get_system_prompt(resolved)
        session.messages = [{"role": "system", "content": system_prompt}]
        session.qa_history = system_prompt
        session.save()
        return session

    @classmethod
    def load(cls, session_dir: Path) -> "ConversationSession":
        metadata = json.loads((session_dir / "session.json").read_text("utf-8"))
        session = cls(
            metadata["session_id"],
            session_dir,
            Path(metadata["work_dir"]),
        )
        session.datasets = metadata.get("datasets", [])
        session.generated_files_by_message = metadata.get("generated_files_by_message", {})
        if session.messages_path.exists():
            session.messages = json.loads(session.messages_path.read_text("utf-8"))
        else:
            session.messages = [
                {"role": "system", "content": get_system_prompt(session.work_dir)}
            ]
        if session.history_path.exists():
            session.qa_history = session.history_path.read_text("utf-8")
        else:
            session.qa_history = get_system_prompt(session.work_dir)
        return session

    def save(self) -> None:
        self.session_dir.mkdir(parents=True, exist_ok=True)
        metadata = {
            "session_id": self.session_id,
            "name": self.name,
            "work_dir": str(self.work_dir),
            "datasets": self.datasets,
            "generated_files_by_message": self.generated_files_by_message,
        }
        self.metadata_path.write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        serializable_messages = [
            _message_as_dict(message) for message in self.messages
        ]
        self.messages_path.write_text(
            json.dumps(
                serializable_messages,
                indent=2,
                ensure_ascii=False,
                default=str,
            ),
            encoding="utf-8",
        )
        self.history_path.write_text(self.qa_history, encoding="utf-8")

    def add_dataset(self, file_path: str | Path) -> tuple[str, str, Path, Any]:
        path = Path(file_path).expanduser().resolve()
        with session_log(self.log_path):
            loaded = load_data(path)
            used_names = {dataset["name"] for dataset in self.datasets}
            base_name = path.stem
            dataset_name = base_name
            number = 2
            while dataset_name in used_names:
                dataset_name = f"{base_name}_{number}"
                number += 1

            schema = generate_basic_schema(
                loaded["data"],
                dataset_name=dataset_name,
                session_dir=self.session_dir,
            )

            data_prompt = get_data_prompt(dataset_name, path)
            self.datasets.append(
                {
                    "name": dataset_name,
                    "path": str(path),
                    "summary": loaded["summary"],
                }
            )
            self.messages.append({"role": "system", "content": data_prompt})
            self.messages.append({"role": "system", "content": 
                                  f"Data schema for {dataset_name}: {json.dumps(schema, indent=2, default=str)}\n"})
            self.qa_history += "\n" + data_prompt
            logger.info("Added dataset %s from %s", dataset_name, path)
            self.save()
        return dataset_name, loaded["summary"], path, loaded.get("sample_data")

    def assistant_propose(self, question: str) -> str:
        self.messages.append({"role": "assistant", "content": question})
        self.qa_history += f"\nA: {question}\n"
        self.save()
        return question

    def rename_dataset(self, file_path: str | Path, new_name: str) -> str:
        path = str(Path(file_path).expanduser().resolve())
        new_name = new_name.strip()
        if not new_name:
            raise ValueError("Dataset name cannot be empty.")
        if "\n" in new_name or "\r" in new_name:
            raise ValueError("Dataset name must be on one line.")

        dataset = next(
            (item for item in self.datasets if item["path"] == path),
            None,
        )
        if dataset is None:
            raise ValueError("The selected dataset is no longer in this session.")

        old_name = dataset["name"]
        if new_name == old_name:
            return old_name
        if any(
            item is not dataset and item["name"].casefold() == new_name.casefold()
            for item in self.datasets
        ):
            raise ValueError(f"A dataset named '{new_name}' already exists.")

        old_marker = f"A dataset referred as '{old_name}' was added."
        new_marker = f"A dataset referred as '{new_name}' was added."
        for message in self.messages:
            if _message_value(message, "role") != "system":
                continue
            content = _message_value(message, "content", "") or ""
            if f"- Location: {path}" not in content or old_marker not in content:
                continue
            if isinstance(message, dict):
                message["content"] = content.replace(old_marker, new_marker, 1)
            else:
                setattr(message, "content", content.replace(old_marker, new_marker, 1))
            break
        else:
            raise RuntimeError("Could not find this dataset's prompt in the session.")

        old_schema_marker = f"Data schema for {old_name}:"
        new_schema_marker = f"Data schema for {new_name}:"
        for message in self.messages:
            if _message_value(message, "role") != "system":
                continue
            content = _message_value(message, "content", "") or ""
            if not content.startswith(old_schema_marker):
                continue
            updated_schema = new_schema_marker + content[len(old_schema_marker):]
            if isinstance(message, dict):
                message["content"] = updated_schema
            else:
                setattr(message, "content", updated_schema)

        dataset["name"] = new_name
        self.qa_history = self.qa_history.replace(old_marker, new_marker, 1)
        self.qa_history = re.sub(
            rf"^{re.escape(old_schema_marker)}",
            lambda match: new_schema_marker,
            self.qa_history,
            flags=re.MULTILINE,
        )
        logger.info("Renamed dataset %s to %s", old_name, new_name)
        self.save()
        return new_name

    def ask(
        self,
        question: str,
        report_status: Callable[[str], None] | None = None,
    ) -> tuple[str, set[Path], set[Path]]:
        with session_log(self.log_path):
            try:
                self.messages.append({"role": "user", "content": question})
                # if report_status:
                #     report_status("Thinking")
                # response = get_llm_response(self.messages)
                answer, images, datasets = get_answer(
                    messages=self.messages,
                    qa_history=self.qa_history,
                    user_question=question,
                    work_dir=self.work_dir,
                    session_dir=self.session_dir,
                    report_status=report_status,
                )
                if images or datasets:
                    self.generated_files_by_message[str(len(self.messages) - 1)] = sorted(
                        {str(Path(path).expanduser().resolve()) for path in (*images, *datasets)}
                    )
                self.qa_history += f"\nQ: {question}\nA: {answer}\n"
                logger.info("Final answer: %s", answer)
                return answer, images, datasets
            except Exception:
                logger.exception("Failed to answer question")
                raise
            finally:
                self.save()

    def display_messages(self) -> list[tuple[str, str, set[Path]]]:
        display: list[tuple[str, str, set[Path]]] = []
        for index, message in enumerate(self.messages):
            role = _message_value(message, "role")
            content = _message_value(message, "content", "") or ""
            tool_calls = _message_value(message, "tool_calls")
            if role == "user" and content:
                display.append(("You", content, set()))
            elif role == "assistant" and content and not tool_calls:
                files = {
                    Path(path) for path in self.generated_files_by_message.get(str(index), [])
                }
                display.append(("Wentat", content, files))
        return display


class SessionManager:
    def __init__(self, sessions_dir: Path = SESSIONS_DIR) -> None:
        self.sessions_dir = sessions_dir
        self.app_state_path = sessions_dir / "app_state.json"
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        self.sessions: dict[str, ConversationSession] = {}
        self.active_id: str | None = None
        self._load()

    def _load(self) -> None:
        for metadata_path in sorted(self.sessions_dir.glob("*/session.json")):
            try:
                session = ConversationSession.load(metadata_path.parent)
                self.sessions[session.session_id] = session
            except Exception:
                logger.exception("Could not restore session from %s", metadata_path)
        if self.app_state_path.exists():
            try:
                saved_id = json.loads(self.app_state_path.read_text("utf-8")).get(
                    "active_session"
                )
                if saved_id in self.sessions:
                    self.active_id = saved_id
            except Exception:
                logger.exception("Could not restore application state")
        if self.active_id is None and self.sessions:
            self.active_id = next(iter(self.sessions))

    @property
    def active(self) -> ConversationSession | None:
        return self.sessions.get(self.active_id) if self.active_id else None

    def get_or_create(self, work_dir: str | Path) -> ConversationSession:
        resolved = Path(work_dir).expanduser().resolve()
        for session in self.sessions.values():
            if session.work_dir == resolved:
                self.select(session.session_id)
                return session

        digest = hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:12]
        slug = re.sub(r"[^A-Za-z0-9_-]+", "-", resolved.name).strip("-")
        session_id = f"{slug or 'workspace'}-{digest}"
        session = ConversationSession.create(
            session_id,
            self.sessions_dir / session_id,
            resolved,
        )
        self.sessions[session_id] = session
        self.select(session_id)
        return session

    def select(self, session_id: str) -> ConversationSession:
        if session_id not in self.sessions:
            raise KeyError(f"Unknown session: {session_id}")
        self.active_id = session_id
        self.app_state_path.write_text(
            json.dumps({"active_session": session_id}, indent=2),
            encoding="utf-8",
        )
        return self.sessions[session_id]


class WorkerSignals(QObject):
    finished = Signal(object)
    error = Signal(str)
    status = Signal(str)


class Worker(QRunnable):
    def __init__(self, function: Callable, *args, status_aware: bool = False) -> None:
        super().__init__()
        self.function = function
        self.args = args
        self.status_aware = status_aware
        self.signals = WorkerSignals()

    def run(self) -> None:
        try:
            if self.status_aware:
                result = self.function(
                    *self.args,
                    report_status=self.signals.status.emit,
                )
            else:
                result = self.function(*self.args)
            self.signals.finished.emit(result)
        except Exception as exc:
            self.signals.error.emit(f"{type(exc).__name__}: {exc}")


class Composer(QTextEdit):
    send_requested = Signal()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if (
            event.key() in (Qt.Key_Return, Qt.Key_Enter)
            and not event.modifiers() & Qt.ShiftModifier
        ):
            self.send_requested.emit()
            return
        super().keyPressEvent(event)


class ClickableLabel(QLabel):
    clicked = Signal()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(event)


class WentatWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.session_manager = SessionManager()
        self.thread_pool = QThreadPool.globalInstance()
        self.busy = False
        self._updating_dataset_list = False
        self.setWindowTitle("Wentat")
        self.resize(1180, 760)
        self.setMinimumSize(900, 600)
        self._build_ui()
        self._apply_styles()
        if self.session_manager.active:
            self._show_session(self.session_manager.active)
        else:
            self._show_no_session()

    @property
    def session(self) -> ConversationSession | None:
        return self.session_manager.active

    def _build_ui(self) -> None:
        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.addWidget(self._build_sidebar())
        splitter.addWidget(self._build_main_panel())
        splitter.setSizes([300, 880])
        self.setCentralWidget(splitter)

    def _build_sidebar(self) -> QWidget:
        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setMinimumWidth(250)
        sidebar.setMaximumWidth(350)
        layout = QVBoxLayout(sidebar)
        layout.setContentsMargins(22, 26, 22, 22)
        layout.setSpacing(14)

        brand = QLabel("WENTAT")
        brand.setObjectName("brand")
        tagline = QLabel("Help everyone understand data better")
        tagline.setObjectName("sidebarTagline")
        tagline.setWordWrap(True)
        layout.addWidget(brand)
        layout.addWidget(tagline)
        layout.addSpacing(16)

        dataset_row = QHBoxLayout()
        dataset_label = QLabel("DATASETS")
        dataset_label.setObjectName("sectionLabel")
        self.add_dataset_button = QPushButton("+")
        self.add_dataset_button.setObjectName("addButton")
        self.add_dataset_button.setFixedSize(34, 34)
        self.add_dataset_button.setToolTip("Add dataset")
        self.add_dataset_button.clicked.connect(self.choose_dataset)
        dataset_row.addWidget(dataset_label)
        dataset_row.addStretch()
        dataset_row.addWidget(self.add_dataset_button)
        layout.addLayout(dataset_row)

        self.dataset_list = QListWidget()
        self.dataset_list.setObjectName("datasetList")
        self.dataset_list.setSpacing(4)
        self.dataset_list.setEditTriggers(
            QAbstractItemView.SelectedClicked
            | QAbstractItemView.DoubleClicked
            | QAbstractItemView.EditKeyPressed
        )
        self.dataset_list.itemChanged.connect(self._dataset_renamed)
        layout.addWidget(self.dataset_list, 1)
        return sidebar

    def _build_main_panel(self) -> QWidget:
        panel = QFrame()
        panel.setObjectName("mainPanel")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(32, 22, 32, 22)
        layout.setSpacing(0)

        header = QHBoxLayout()
        header.setSpacing(0)
        self.workspace_name = ClickableLabel("No working directory")
        self.workspace_name.setObjectName("workspaceName")
        self.workspace_name.setCursor(Qt.PointingHandCursor)
        self.workspace_name.setToolTip("Click to switch working directory")
        self.workspace_name.clicked.connect(self.open_session_menu)
        header.addWidget(self.workspace_name)
        header.addStretch()

        self.status = QLabel("Add a working directory")
        self.status.setObjectName("statusPill")
        header.addWidget(self.status)
        header.addSpacing(16)

        self.add_workspace_button = QPushButton("+")
        self.add_workspace_button.setObjectName("workspaceAddButton")
        self.add_workspace_button.setFixedSize(34, 34)
        self.add_workspace_button.setToolTip("Add working directory")
        self.add_workspace_button.clicked.connect(self.choose_work_directory)
        header.addWidget(self.add_workspace_button)
        layout.addLayout(header)
        layout.addSpacing(14)

        self.chat_scroll = QScrollArea()
        self.chat_scroll.setObjectName("chatScroll")
        self.chat_scroll.setWidgetResizable(True)
        self.chat_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.chat_content = QWidget()
        self.chat_content.setObjectName("chatContent")
        self.chat_layout = QVBoxLayout(self.chat_content)
        self.chat_layout.setContentsMargins(22, 24, 22, 24)
        self.chat_layout.setSpacing(14)
        self.chat_layout.addItem(
            QSpacerItem(1, 1, QSizePolicy.Minimum, QSizePolicy.Expanding)
        )
        self.chat_scroll.setWidget(self.chat_content)
        layout.addWidget(self.chat_scroll, 1)

        composer_frame = QFrame()
        composer_frame.setObjectName("composerFrame")
        composer_layout = QHBoxLayout(composer_frame)
        composer_layout.setContentsMargins(14, 7, 8, 7)
        composer_layout.setSpacing(12)
        self.composer = Composer()
        self.composer.setObjectName("composer")
        self.composer.setPlaceholderText(
            "Ask a question about your data…  (Shift+Enter for a new line)"
        )
        self.composer.setMinimumHeight(27)
        self.composer.setMaximumHeight(60)
        self.composer.send_requested.connect(self.send_question)
        composer_layout.addWidget(self.composer, 1)
        self.send_button = QPushButton()
        self.send_button.setObjectName("sendButton")
        self.send_button.setToolTip("Send message")
        self.send_button.setFixedSize(36, 36)
        self.send_button.setIconSize(QSize(16, 16))
        self.send_button.setIcon(media_icon("play"))
        self.send_button.clicked.connect(self.send_question)
        composer_layout.addWidget(self.send_button, alignment=Qt.AlignBottom)
        layout.addWidget(composer_frame)
        return panel

    def _apply_styles(self) -> None:
        self.setStyleSheet(
            """
            * { font-family: "Avenir Next", "Helvetica Neue", Arial; color: #132018; }
            QMainWindow, #mainPanel { background: #F5F9F2; }
            #sidebar { background: #829B70; border-right: 1px solid #91AD86; }
            #brand {
                font-size: 30px; font-weight: 800; letter-spacing: 3px;
                color: #000000;
            }
            #sidebarTagline { color: #26382D; font-size: 12px; }
            #workspaceName {
                font-size: 20px; font-weight: 700; color: #102317;
                padding: 6px 8px; border-radius: 8px;
            }
            #workspaceName:hover { background: #D1E4CB; color: #29653A; }
            #sectionLabel {
                color: #000000; font-size: 14px; font-weight: 700;
                letter-spacing: 1px;
            }
            QPushButton {
                border: none; border-radius: 10px; font-size: 13px;
                font-weight: 600; padding: 8px 12px;
            }
            QPushButton:disabled { background: #C8D4C4; color: #7C887E; }
            #sendButton, #addButton, #workspaceAddButton {
                background: #29653A; color: white; padding: 0;
            }
            #sendButton:hover, #addButton:hover, #workspaceAddButton:hover {
                background: #347B48;
            }
            #sendButton:pressed, #addButton:pressed, #workspaceAddButton:pressed {
                background: #1E4D2B;
            }
            #sendButton { border-radius: 18px; }
            #addButton, #workspaceAddButton {
                border-radius: 17px; font-size: 18px; font-weight: 600;
            }
            #datasetList {
                background: #F5F9F2;
                border: 1px solid #9EB895; border-radius: 12px;
                padding: 7px; outline: none; font-size: 14px;
            }
            #datasetList::item {
                background: transparent; border-radius: 8px; padding: 10px 8px;
            }
            #datasetList::item:selected { background: #326E42; color: white; }
            #chatScroll {
                background: #F5F9F2; border: none; border-radius: 0;
            }
            #chatContent { background: #F5F9F2; }
            #composerFrame {
                background: #F8FBF6; border: 1px solid #AFC4A7;
                border-radius: 15px;
            }
            #composer {
                background: transparent; border: none; font-size: 14px;
                selection-background-color: #8DBA91;
            }
            #statusPill {
                background: #E1F0DC; color: #31513A;
                border: 1px solid #A7C39F; border-radius: 12px;
                padding: 6px 12px; font-size: 11px; font-weight: 600;
            }
            QMenu {
                background: #F6FAF3; border: 1px solid #9EB895;
                border-radius: 10px; padding: 6px;
            }
            QMenu::item { padding: 9px 24px 9px 12px; border-radius: 6px; }
            QMenu::item:selected { background: #B8D7AD; }
            QScrollBar:vertical {
                background: transparent; width: 10px; margin: 4px;
            }
            QScrollBar::handle:vertical {
                background: #A5BCA0; border-radius: 5px; min-height: 28px;
            }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
            QScrollBar:horizontal {
                background: transparent; height: 10px; margin: 4px;
            }
            QScrollBar::handle:horizontal {
                background: #A5BCA0; border-radius: 5px; min-width: 28px;
            }
            QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0; }
            QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {
                background: transparent;
            }
            QSplitter::handle { background: #91AD86; width: 1px; }
            """
        )

    def _show_no_session(self) -> None:
        self.workspace_name.setText("No working directory")
        self.workspace_name.setToolTip("No saved working directories yet")
        self.dataset_list.clear()
        self._clear_chat()
        self.add_message(
            "Wentat",
            "Add a working directory with the + button to start a session.",
        )
        self._set_busy(False)

    def _show_session(self, session: ConversationSession) -> None:
        self.session_manager.select(session.session_id)
        self.workspace_name.setText(session.name)
        self.workspace_name.setToolTip(
            f"{session.work_dir}\nClick to switch working directory"
        )
        self._updating_dataset_list = True
        self.dataset_list.clear()
        for dataset in session.datasets:
            self._add_dataset_item(dataset["name"], dataset["path"])
        self._updating_dataset_list = False
        self._clear_chat()
        display_messages = session.display_messages()
        if display_messages:
            for role, content, files in display_messages:
                self.add_message(role, content, generated_files=files)
        else:
            self.add_message(
                "Wentat",
                "This workspace is ready. Add a dataset or ask a question.",
            )
        self._set_busy(False)

    def open_session_menu(self) -> None:
        if self.busy:
            return
        menu = QMenu(self)
        if not self.session_manager.sessions:
            empty = menu.addAction("No working directories")
            empty.setEnabled(False)
        else:
            for session in sorted(
                self.session_manager.sessions.values(),
                key=lambda item: str(item.work_dir).lower(),
            ):
                action = menu.addAction(str(session.work_dir))
                action.setCheckable(True)
                action.setChecked(
                    session.session_id == self.session_manager.active_id
                )
                action.triggered.connect(
                    lambda _checked=False, sid=session.session_id: self.switch_session(
                        sid
                    )
                )
        menu.exec(
            self.workspace_name.mapToGlobal(self.workspace_name.rect().bottomLeft())
        )

    def switch_session(self, session_id: str) -> None:
        if self.busy:
            return
        try:
            session = self.session_manager.select(session_id)
            self._show_session(session)
        except Exception as exc:
            QMessageBox.critical(self, "Unable to switch workspace", str(exc))

    def choose_work_directory(self) -> None:
        if self.busy:
            return
        start_dir = str(self.session.work_dir) if self.session else str(Path.home())
        directory = QFileDialog.getExistingDirectory(
            self,
            "Add working directory",
            start_dir,
        )
        if not directory:
            return
        try:
            session = self.session_manager.get_or_create(directory)
            self._show_session(session)
        except Exception as exc:
            QMessageBox.critical(self, "Unable to add working directory", str(exc))

    def choose_dataset(self) -> None:
        if self.session is None or self.busy:
            return
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Add dataset",
            str(self.session.work_dir),
            DATA_FILTER,
        )
        if not file_path:
            return
        self._set_busy(True, "Reading dataset")
        worker = Worker(self.session.add_dataset, file_path)
        worker.signals.finished.connect(self._dataset_added)
        worker.signals.error.connect(self._worker_failed)
        self.thread_pool.start(worker)

    def _dataset_added(self, result: object) -> None:
        name, summary, path, preview = result
        self._add_dataset_item(name, path)
        message = html.escape(f"Added {name}. {summary}").replace("\n", "<br>")
        self.add_message("Wentat", f"<html>{message}</html>", sample_data=preview)
        question = self.session.assistant_propose(
            question="Please briefly describe background of this uploaded dataset and I will propose interesting questions to work on."
        )
        self.add_message("Wentat", question)
        self._set_busy(False)

    def _add_dataset_item(self, name: str, file_path: str | Path) -> None:
        path = str(Path(file_path).expanduser().resolve())
        item = QListWidgetItem(name)
        item.setFlags(item.flags() | Qt.ItemIsEditable)
        item.setData(Qt.UserRole, path)
        item.setData(Qt.UserRole + 1, name)
        item.setToolTip(f"{path}\nClick the name again to edit it")
        self.dataset_list.addItem(item)

    def _dataset_renamed(self, item: QListWidgetItem) -> None:
        if self._updating_dataset_list or self.session is None:
            return
        old_name = item.data(Qt.UserRole + 1)
        new_name = item.text().strip()
        try:
            saved_name = self.session.rename_dataset(
                item.data(Qt.UserRole),
                new_name,
            )
            self._updating_dataset_list = True
            item.setText(saved_name)
            item.setData(Qt.UserRole + 1, saved_name)
            self.status.setText("Dataset renamed")
        except Exception as exc:
            self._updating_dataset_list = True
            item.setText(old_name)
            QMessageBox.warning(self, "Unable to rename dataset", str(exc))
        finally:
            self._updating_dataset_list = False

    def send_question(self) -> None:
        if self.session is None or self.busy:
            return
        question = self.composer.toPlainText().strip()
        if not question:
            return
        self.composer.clear()
        self.add_message("You", question)
        self._set_busy(True, "Thinking")
        worker = Worker(self.session.ask, question, status_aware=True)
        worker.signals.status.connect(self.status.setText)
        worker.signals.finished.connect(self._answer_ready)
        worker.signals.error.connect(self._worker_failed)
        self.thread_pool.start(worker)

    def _answer_ready(self, result: object) -> None:
        answer, images, datasets = result
        self.add_message("Wentat", answer, generated_files=set(images) | set(datasets))
        self._set_busy(False)

    def _worker_failed(self, error: str) -> None:
        self.add_message("Wentat", f"Something went wrong:\n{error}")
        self._set_busy(False)
        QMessageBox.critical(self, "Wentat error", error)

    def _open_generated_file(self, path: Path) -> None:
        if not path.is_file():
            QMessageBox.warning(self, "File unavailable", f"File no longer exists:\n{path}")
        elif not QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
            QMessageBox.warning(self, "Unable to open file", f"Could not open:\n{path}")

    def add_message(
        self, role: str, text: str, sample_data: Any = None,
        generated_files: set[Path] | None = None,
    ) -> None:
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        bubble = QFrame()
        bubble.setObjectName("userBubble" if role == "You" else "assistantBubble")
        bubble.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        bubble_layout = QVBoxLayout(bubble)
        bubble_layout.setContentsMargins(16, 12, 16, 12)
        bubble_layout.setSpacing(5)
        role_label = QLabel(role.upper())
        role_label.setObjectName("bubbleRole")
        message = QLabel()
        if role == "You":
            message.setTextFormat(Qt.PlainText)
            message.setText(text)
        else:
            message.setTextFormat(Qt.RichText)
            if text.startswith("<html>"):
                message.setText(text)
            else:
                message.setText(_chat_markdown_html(text))
        message.setObjectName("bubbleText")
        message.setWordWrap(True)
        message.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        message.setTextInteractionFlags(Qt.TextSelectableByMouse | Qt.LinksAccessibleByMouse)
        message.setOpenExternalLinks(True)
        bubble_layout.addWidget(role_label)
        bubble_layout.addWidget(message)
        file_buttons = QHBoxLayout()
        file_buttons.setSpacing(8)
        for file_path in sorted(generated_files or (), key=str):
            file_path = Path(file_path).expanduser().resolve()
            button = QPushButton(f"Open {file_path.name}")
            button.setToolTip(str(file_path))
            button.clicked.connect(
                lambda checked=False, path=file_path: self._open_generated_file(path)
            )
            file_buttons.addWidget(button)
        if generated_files:
            file_buttons.addStretch()
            bubble_layout.addLayout(file_buttons)
        if sample_data is not None:
            bubble_layout.addWidget(QLabel("First 10 rows"))
            table = QTableWidget(len(sample_data), len(sample_data.columns))
            table.setHorizontalHeaderLabels([str(column) for column in sample_data.columns])
            table.verticalHeader().hide()
            table.setEditTriggers(QAbstractItemView.NoEditTriggers)
            table.setShowGrid(True)
            table.setGridStyle(Qt.SolidLine)
            table.setStyleSheet(
                "QTableWidget { gridline-color: #000000; background: white; "
                "color: #142018; border: 1px solid #000000; }"
                "QTableWidget::item { border: none; padding: 4px; }"
                "QHeaderView::section { background: white; color: #142018; "
                "border: none; border-right: 1px solid black; "
                "border-bottom: 1px solid black; padding: 4px; font-weight: bold; }"
            )
            for row_index, values in enumerate(sample_data.itertuples(index=False, name=None)):
                for column_index, value in enumerate(values):
                    table.setItem(row_index, column_index, QTableWidgetItem(str(value)))
            table.resizeColumnsToContents()
            table.resizeRowsToContents()
            table.setFixedHeight(
                table.horizontalHeader().height()
                + sum(table.rowHeight(index) for index in range(table.rowCount()))
                + table.horizontalScrollBar().sizeHint().height() + 4
            )
            bubble_layout.addWidget(table)
        bubble.setStyleSheet(
            """
            #userBubble {
                background: #E1F0DC; border: 1px solid #8FB584;
                border-radius: 14px;
            }
            #assistantBubble {
                background: white; border: 1px solid #C7D7C1;
                border-radius: 14px;
            }
            #bubbleRole {
                color: #42604A; font-size: 10px; font-weight: 700;
                letter-spacing: 1px;
            }
            #bubbleText { color: #142018; font-size: 14px; }
            """
        )
        row.addWidget(bubble, 1)
        self.chat_layout.insertLayout(self.chat_layout.count() - 1, row)
        self._scroll_to_bottom()

    def _clear_chat(self) -> None:
        while self.chat_layout.count() > 1:
            item = self.chat_layout.takeAt(0)
            if item.layout():
                while item.layout().count():
                    child = item.layout().takeAt(0)
                    if child.widget():
                        child.widget().deleteLater()

    def _scroll_to_bottom(self) -> None:
        QApplication.processEvents()
        bar = self.chat_scroll.verticalScrollBar()
        bar.setValue(bar.maximum())

    def _set_busy(self, busy: bool, status: str | None = None) -> None:
        self.busy = busy
        ready = self.session is not None
        self.send_button.setIcon(media_icon("pause" if busy else "play"))
        self.send_button.setToolTip("Working…" if busy else "Send message")
        self.workspace_name.setEnabled(not busy)
        self.add_workspace_button.setEnabled(not busy)
        self.add_dataset_button.setEnabled(ready and not busy)
        self.composer.setEnabled(ready and not busy)
        self.send_button.setEnabled(ready and not busy)
        self.status.setText(status or ("Ready" if ready else "Add a working directory"))
        if ready and not busy:
            self.composer.setFocus()


def main() -> None:
    configure_logging()
    app = QApplication(sys.argv)
    app.setApplicationName("Wentat")
    app.setOrganizationName("Wentat")
    app.setStyle("Fusion")
    app.setFont(QFont("Avenir Next", 12))
    window = WentatWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
