# Native RAG (native-rag)

Ask questions about files on your Mac and your Apple Notes. Answers stay local: a Python CLI talks to Ollama, the index lives on disk, and nothing is sent to a cloud API.

Drop `.txt`, `.md`, and `.pdf` files into `~/native-rag/docs`, then:

```text
native-rag q "What did I write about the Q3 plan?"
```

macOS only.

## Install

Requires Python 3.11+ and [Ollama](https://ollama.com) (`brew install ollama`).

```bash
pipx install git+https://github.com/iamsahoo/native-rag.git
native-rag setup
native-rag sync
```

`native-rag setup` starts Ollama, keeps it running at login, and downloads the default models (`llama3.2:3b` and `nomic-embed-text`). That can take a few minutes.

`native-rag sync` creates `~/native-rag/docs`, exports Apple Notes, and builds the index. macOS may ask for Notes permission; allow it, then run `native-rag sync` again.

If `sync` or `q` says `Run native-rag setup.`, run setup again.

To upgrade:

```bash
pipx upgrade native-rag
```

## Usage

```bash
native-rag setup                               # start Ollama and pull default models
native-rag sync                                # export Notes and rebuild the index
native-rag q "What is the Admission fee?"      # quote the question
native-rag model                               # show the current chat model
native-rag model use qwen3.5:4b                # pull a model and use it for answers
```

Add your own files later:

```bash
cp notes.md ~/native-rag/docs/
native-rag sync
native-rag q "Summarize notes.md"
```

Quote the question. In zsh, `?` and `*` are globs, so `native-rag q what is acats?` fails before native-rag runs.

`native-rag q` needs an index. Run `native-rag sync` first.

## Where files live

| Path | Role |
|------|------|
| `~/native-rag/docs` | Your documents (`.txt`, `.md`, `.pdf`) |
| `~/native-rag/docs/apple-notes/` | Exported Apple Notes |
| `~/native-rag/database` | Vector index (`index.json` + `vectors.npy`) |
| `~/.native-rag/config.toml` | Chat and embedding model names |

Your own files under `~/native-rag/docs` are kept. The `apple-notes/` folder is replaced on each successful Notes export. Locked notes and attachments are skipped.

## Run from source

```bash
git clone https://github.com/iamsahoo/native-rag.git
cd native-rag
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
native-rag setup
native-rag sync
```

Run the tests (no extra dependencies needed):

```bash
python -m unittest discover -s tests -t .
```

## Uninstall

```bash
pipx uninstall native-rag
rm -rf ~/native-rag ~/.native-rag
```
