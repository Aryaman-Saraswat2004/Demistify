import zipfile
import os
import tempfile
from PyPDF2 import PdfReader
from io import BytesIO
import markdown
from bs4 import BeautifulSoup
import re
from typing import List
from nltk.tokenize import sent_tokenize
import ast

def split_into_chunks(text: str, max_words: int = 75) -> List[str]:
    sentences = sent_tokenize(text)
    chunks = []
    current_chunk = []

    for sentence in sentences:
        words = sentence.split()
        if sum(len(s.split()) for s in current_chunk) + len(words) > max_words:
            if current_chunk:
                chunks.append(" ".join(current_chunk))
                current_chunk = []
        current_chunk.append(sentence)

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks

def process_plaintext(text: str, source: str):
    all_chunks = []
    paragraphs = re.split(r"\n\s*\n", text.strip())
    chunk_id = 0
    for para in paragraphs:
        para = para.strip()
        if not para:
            continue

        chunks = split_into_chunks(para)
        for chunk in chunks:
            all_chunks.append({
                "content": chunk,
                "doc_type": "text",
                "source": source,
                "index": chunk_id
            })
            chunk_id += 1
    return all_chunks

def process_pdf(pdf_bytes: bytes, source: str):
    reader = PdfReader(BytesIO(pdf_bytes))
    chunks = []
    chunk_id = 0
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        paragraphs = re.split(r"\n\s*\n", text.strip())
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            sub_chunks = split_into_chunks(para)
            for sub in sub_chunks:
                chunks.append({
                    "content": sub,
                    "doc_type": "pdf",
                    "source": source,
                    "page": i + 1,
                    "index": chunk_id
                })
                chunk_id += 1
    return chunks

def extract_python_chunks(code, file_name, source):
    chunks = []
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []  # Skip files with invalid syntax
    except ValueError:
        # ast.parse raises ValueError (not SyntaxError) for a source string
        # containing null bytes -- e.g. a .py file that isn't actually UTF-8
        # text (wrong encoding, or a binary/compiled file misnamed .py).
        # process_code_zip reads every file with errors="ignore", which
        # doesn't strip embedded nulls, so this is a real, reachable input,
        # not a hypothetical: an unhandled ValueError here previously
        # crashed the whole /upload request with a 500 over a single bad
        # file in the zip. Skip it like any other unparseable file instead.
        return []

    lines = code.splitlines()
    chunk_id = 0

    def add_chunk(start_lineno, end_lineno):
        nonlocal chunk_id
        chunk = "\n".join(lines[start_lineno:end_lineno]).strip()
        if len(chunk) > 20:
            chunks.append({
                "content": chunk,
                "doc_type": "code",
                "source": source,
                "file_name": file_name,
                "index": chunk_id
            })
            chunk_id += 1

    def node_end(node, fallback):
        end_lineno = getattr(node, 'end_lineno', None)
        if end_lineno is None:
            # Estimate end line manually if not available (Python <3.8 fallback)
            end_lineno = max([c.lineno for c in ast.walk(node) if hasattr(c, 'lineno')], default=fallback)
        return end_lineno

    # ast.iter_child_nodes(tree) only reached the module's *direct* children,
    # so a method defined inside a class was never its own chunk -- the whole
    # class collapsed into one blob and individual methods were invisible to
    # retrieval. ast.walk(tree) reaches every nested def: methods, methods of
    # nested classes, and nested/closure functions alike.
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            # Chunk the class's own preamble (decorators, base classes,
            # docstring, class-level attributes) on its own, rather than
            # re-emitting the whole class body -- that would just duplicate
            # every method chunk verbatim inside a second, bigger chunk.
            method_starts = [
                child.lineno - 1 for child in node.body
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
            ]
            preamble_end = min(method_starts) if method_starts else node_end(node, node.lineno - 1)
            add_chunk(node.lineno - 1, preamble_end)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            add_chunk(node.lineno - 1, node_end(node, node.lineno - 1))

    return chunks

def extract_js_ts_chunks(code: str, file_name: str, source: str, min_chunk_size: int = 100):
    """
    Extracts classes, functions, and arrow functions from JS/TS code into chunks.
    Small chunks are merged with the previous one until the minimum size is reached.
    """
    chunks = []

    # Regex to detect start of a block
    pattern = re.compile(
        r"""
        (class\s+\w+\s*{) |                       # class MyClass {
        (function\s+\w+\s*\([^)]*\)\s*{) |        # function foo(...) {
        (\w+\s*=\s*\([^)]*\)\s*=>\s*{)            # const foo = (...) => {
        """,
        re.VERBOSE
    )

    def extract_block(start_index):
        """Extracts a block with balanced braces starting at the first '{'."""
        brace_count = 0
        in_string = False
        string_char = ""
        escape = False

        for i in range(start_index, len(code)):
            char = code[i]

            # Handle string literals
            if in_string:
                if escape:
                    escape = False
                elif char == "\\":
                    escape = True
                elif char == string_char:
                    in_string = False
            else:
                if char in ("'", '"', "`"):
                    in_string = True
                    string_char = char
                elif char == "{":
                    brace_count += 1
                elif char == "}":
                    brace_count -= 1
                    if brace_count == 0:
                        return code[start_index:i + 1]
        return None  # unbalanced block

    raw_chunks = []
    for match in pattern.finditer(code):
        start = match.start()
        brace_start = code.find("{", start)
        if brace_start != -1:
            block = extract_block(brace_start)
            if block:
                chunk = code[start:brace_start] + block
                chunk = chunk.strip()
                if len(chunk) > 0:
                    raw_chunks.append(chunk)

    # Merge small chunks until they reach the minimum size
    merged_chunks = []
    buffer = ""

    for chunk in raw_chunks:
        if len(buffer) + len(chunk) < min_chunk_size:
            buffer += "\n\n" + chunk if buffer else chunk
        else:
            if buffer:
                merged_chunks.append(buffer.strip())
                buffer = ""
            merged_chunks.append(chunk.strip())

    if buffer:
        merged_chunks.append(buffer.strip())

    # Wrap final chunks in metadata with index
    for idx, c in enumerate(merged_chunks):
        chunks.append({
            "content": c,
            "doc_type": "code",
            "source": source,
            "file_name": file_name,
            "index": idx
        })

    return chunks

def fallback_chunker(code, file_name, source, min_chunk_size=20):
    chunks = []
    lines = code.splitlines()
    buffer = []
    brace_balance = 0
    chunk_id = 0  # to track the index

    def flush_buffer():
        nonlocal buffer, chunk_id
        chunk = "\n".join(buffer).strip()
        if len(chunk) >= min_chunk_size:
            chunks.append({
                "content": chunk,
                "doc_type": "code",
                "source": source,
                "file_name": file_name,
                "index": chunk_id
            })
            chunk_id += 1
        buffer = []

    for line in lines:
        stripped = line.strip()

        # Start a new logical block on function/class/etc. keywords
        if re.match(r"^(public|private|protected|class|interface|enum|def|function|\w+\s*\(.*\)\s*\{?)", stripped):
            if buffer:
                flush_buffer()

        buffer.append(line)

        # Track brace balance
        brace_balance += line.count("{") - line.count("}")

        # If brace-balanced and current buffer is long enough, consider ending block
        if brace_balance == 0 and buffer:
            flush_buffer()

    # Flush remaining buffer
    if buffer:
        flush_buffer()

    return chunks

IGNORED_DIRS = {
    "node_modules", "venv", ".venv", "env", ".git", "dist", "build",
    "out", ".next", "__pycache__", ".idea", ".vscode", "target",
    "vendor", ".cache", "coverage", ".gradle", ".tox", ".pytest_cache", "site-packages"
}

def process_code_zip(zip_bytes: bytes, source: str):
    """Chunk every supported source file inside a ZIP.

    `source` (the archive's own filename) is accepted for signature symmetry
    with the other process_* chunkers but deliberately not used as the chunk
    `source`: each chunk records the *individual file* it came from instead.
    That per-file granularity is what makes reading-order edges meaningful --
    compute_directed_edges only compares chunk positions within a shared
    source, and every chunk in the archive sharing one "app.zip" source would
    collapse the whole upload into a single bogus ordering.
    """
    chunks = []

    with tempfile.TemporaryDirectory() as tmpdir:
        zip_path = os.path.join(tmpdir, "code.zip")
        with open(zip_path, "wb") as f:
            f.write(zip_bytes)

        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(tmpdir)

        for root, dirs, files in os.walk(tmpdir):
            # Prune ignored directories so os.walk doesn't traverse into them
            dirs[:] = [d for d in dirs if d not in IGNORED_DIRS and not d.startswith('.')]

            for file in files:
                if file.endswith((".py", ".js", ".ts", ".jsx", ".tsx", ".java", ".cpp", ".asm")) and not file.endswith((".min.js", ".bundle.js")):
                    filepath = os.path.join(root, file)
                    # Skip files larger than 500KB (likely data/bundled code)
                    if os.path.getsize(filepath) > 500 * 1024:
                        continue

                    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                        code = f.read()

                    file_source = file

                    if file.endswith(".py"):
                        chunks.extend(extract_python_chunks(code, file, file_source))
                    elif file.endswith((".js", ".ts", ".jsx", ".tsx")):
                        # extract_js_ts_chunks pattern-matches on `class`,
                        # `function`, and arrow-function syntax, which is the
                        # same surface JSX/TSX components are written with
                        # (`function Foo() {}` / `const Foo = () => {}`).
                        # Only .js/.ts reached it before, so every React
                        # component fell through to the naive line-based
                        # fallback below instead.
                        chunks.extend(extract_js_ts_chunks(code, file, file_source))
                    else:
                        chunks.extend(fallback_chunker(code, file, file_source))

    return chunks


def process_markdown(text: str, source: str):
    chunks = []
    chunk_id=0
    html = markdown.markdown(text)
    soup = BeautifulSoup(html, features="html.parser")
    for section in soup.find_all(["h1", "h2", "h3", "p"]):
        content = section.get_text().strip()
        if content:
            chunks.append({
                "content": content,
                "doc_type": "readme",
                "source": source,
                "index": chunk_id
            })
            chunk_id+=1
    return chunks