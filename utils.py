import json
from datetime import datetime
from pathlib import Path
import pandas as pd


def find_generated_files(
    directory: str | Path,
    previous_timestamp: float | datetime,
) -> list[Path]:
    """Return sorted absolute paths of files modified after a timestamp.

    Search includes subdirectories. Pass a Unix timestamp from ``time.time()``
    recorded before running code, or a ``datetime`` (naive values use local time).
    Existing files overwritten after the timestamp are included as well as new
    files; timestamps alone cannot distinguish those cases. Unchanged files
    copied with preserved modification times may not be detected.
    """
    directory = Path(directory).expanduser().resolve()
    if not directory.exists():
        raise FileNotFoundError(f"Directory not found: {directory}")
    if not directory.is_dir():
        raise NotADirectoryError(f"Not a directory: {directory}")
    cutoff = (
        previous_timestamp.timestamp()
        if isinstance(previous_timestamp, datetime)
        else float(previous_timestamp)
    )
    generated_files = []
    for path in directory.rglob("*"):
        try:
            if not path.is_symlink() and path.is_file() and path.stat().st_mtime > cutoff:
                generated_files.append(path)
        except FileNotFoundError:
            # A running process may remove a file during the scan.
            continue
    return sorted(generated_files)


def load_data(file_path: Path) -> dict:
    """Load given data file, produce a brief dataset information"""
    p = file_path.expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"File not found: {p}")
    ext = p.suffix.lower()

    if ext in (".csv",):
        df = pd.read_csv(p)
    elif ext in (".xlsx", ".xls"):
        df = pd.read_excel(p)
    elif ext in (".txt",):
        df = pd.read_csv(p, sep=None, engine="python")
    elif ext in (".sas7bdat",):
        encodings = [None, "latin-1", "utf-8", "iso-8859-1", "cp1252"]
        df = pd.DataFrame()
        for enc in encodings:
            try:
                df = pd.read_sas(p, encoding=enc)
                break
            except Exception:
                # Non-encoding error - don't retry
                continue
    else:
        df = pd.DataFrame()
        return {"data": df, 
                "summary": "unsupported data format, no preview information available."}

    return {"data": df,
            "summary": (
                f"Data frame with {len(df)} rows × {len(df.columns)} columns.\n"
                f"Columns: {', '.join(df.columns.tolist())}"
            ),
            "sample_data": df.head(10)}


def get_col_schema(col_series) -> dict:
    """get one column's schema"""
    col_nna = col_series.dropna()
    col_info = {'all missing': False}

    if len(col_nna) == 0:
        col_info['all missing'] = True
        return col_info

    # get data type, min, max
    if pd.api.types.is_integer_dtype(col_nna):
        col_info['type'] = 'integer'
 
    elif pd.api.types.is_float_dtype(col_nna):
        col_info['type'] = 'number'

    elif pd.api.types.is_bool_dtype(col_nna):
        col_info['type'] = 'boolean'

    elif pd.api.types.is_datetime64_any_dtype(col_nna):
        col_info['type'] = 'datetime64'
        col_info['format'] = 'date-time'

    else: 
        col_info['type'] = 'string'
        if col_nna.dtype == object:
            col_nna = col_nna.apply(
                lambda x: x.decode("latin-1", errors="replace") if isinstance(x, bytes) else x
            )
        # check if string formatted data-time
        converted = pd.to_datetime(col_nna, errors='coerce')
        if (converted.notna().sum() / len(col_nna)) >= 0.9: # ad hoc threshold
            col_info['format'] = 'date-time'
        # check if categorical 
        else:
            unique_values = col_nna.astype(str).unique()
            if len(unique_values) <= 10:  # ad hoc threshold
                col_info['enum'] = sorted(unique_values.tolist())

    return col_info
    

def generate_basic_schema(
    df,
    dataset_name: str | None = None,
    session_dir: str | Path | None = None,
):
    """Generate a dataset schema and optionally persist it for a session."""
    if len(df) == 0:
        return "No data schema available, please read data and figure out variables information first"

    schema = {}
    for column in df.columns:
        col_key = column.decode("latin-1", errors="replace") if isinstance(column, bytes) else str(column)
        schema[col_key] = get_col_schema(df[column])

    if dataset_name is not None and session_dir is not None:
        schema_path = Path(session_dir) / "data_schemas.json"
        schemas = json.loads(schema_path.read_text("utf-8")) if schema_path.exists() else {}
        schemas[dataset_name] = schema
        schema_path.write_text(json.dumps(schemas, ensure_ascii=False), encoding="utf-8")

    return schema


def load_saved_schema(data_name: str, session_dir: str | Path) -> dict:
    """Return a dataset's saved schema from ``session_dir``."""
    schema_path = Path(session_dir).expanduser().resolve() / "data_schemas.json"
    if not schema_path.exists():
        raise FileNotFoundError(
            f"No saved data schemas found in session directory: {session_dir}"
        )

    schemas = json.loads(schema_path.read_text(encoding="utf-8"))
    if data_name not in schemas:
        raise KeyError(f"No saved schema found for dataset: {data_name}")
    return schemas[data_name]
