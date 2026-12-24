# ai-agent

Standalone AI agent for OpenSVC cluster diagnostics, used by the OpenSVC webapp.

## Requirements

- Go 1.25.5 or later to build.
- An OpenSVC MCP server on the same host, with its local Unix socket.
- An LLM endpoint and model.
- A TLS certificate covering the agent's hostname, with its private key.

## Install

From the repository root, on a Linux host:

```bash
go build -o bin/opensvc-ai-agentd ./cmd/opensvc-ai-agentd
sudo useradd --system --user-group --no-create-home --shell /usr/sbin/nologin opensvc-ai
sudo install -Dm755 bin/opensvc-ai-agentd /usr/local/libexec/opensvc-ai-agentd
sudo install -d -m750 -o root -g opensvc-ai /etc/opensvc-ai
sudo install -d -m700 -o opensvc-ai -g opensvc-ai /var/lib/opensvc-ai-agent
```

Place the TLS certificate at `/etc/opensvc-ai/agent.crt` and the private key
at `/etc/opensvc-ai/agent.key`. Both must be readable by `opensvc-ai`; restrict
the private key to that user.

## Configure

Create `/etc/opensvc-ai/agent-llm.env`, owned by `root:opensvc-ai` with mode `0640`:

```dotenv
OPENSVC_AI_LISTEN_ADDR=0.0.0.0:8090
OPENSVC_AI_TLS_CERT_FILE=/etc/opensvc-ai/agent.crt
OPENSVC_AI_TLS_KEY_FILE=/etc/opensvc-ai/agent.key
OPENSVC_AI_CONVERSATION_DB_PATH=/var/lib/opensvc-ai-agent/conversations.db
OPENSVC_AI_OM3_MCP_SOCKET=/run/opensvc-mcp/delegated.sock

OPENSVC_AI_LLM_PROTOCOL=responses
OPENSVC_AI_LLM_BASE_URL=https://llm.example.test/v1
OPENSVC_AI_LLM_MODEL=your-model
OPENSVC_AI_LLM_AUTH_MODE=bearer
OPENSVC_AI_LLM_API_TOKEN=replace-me
```

Replace the example values. The conversation database is created on first
start. The agent refuses a database written by another schema version: remove
the file to start with an empty one. Use `chat_completions` instead of
`responses` when required by the provider. For a provider without authentication, set
`OPENSVC_AI_LLM_AUTH_MODE=none` and omit the API token.

For the Anthropic Messages API, use:

```dotenv
OPENSVC_AI_LLM_PROTOCOL=messages
OPENSVC_AI_LLM_BASE_URL=https://api.anthropic.com/v1
OPENSVC_AI_LLM_MODEL=your-anthropic-model
OPENSVC_AI_LLM_AUTH_MODE=api_key
OPENSVC_AI_LLM_API_TOKEN=replace-me
```

`api_key` sends `x-api-key`; `bearer` remains available for Messages endpoints.
`api_key` works with the `responses` and `chat_completions` protocols too, in
the `api-key` header of an Azure OpenAI gateway by default;
`OPENSVC_AI_LLM_AUTH_HEADER` names another, such as
`Ocp-Apim-Subscription-Key` for Azure API Management.
Messages requests ask the provider to cache, for five minutes, the tools and
the system prompt, and the conversation up to its last message, which the
next model call of the turn reads again, but on its last call, which takes
no tool call and would read it nowhere. A prompt that comes with the context
of the interface is cached up to its text, the context after it. A cache
point at the prompt of the last turn of the history lets the next turn read
the conversation up to it from the cache: the results of that turn, sent
whole, are compact at the next turn (see the history compaction in
[docs/api.md](docs/api.md)). The audit line `llm_usage` of each call tells the
tokens read from and written to the cache.
Messages supports streamed text and MCP tool calls, without provider-hosted
tools. The thinking of a model that thinks by default, such as the recent
Claude models, is never shown, and counts in
`OPENSVC_AI_LLM_MAX_OUTPUT_TOKENS`: raise it, as 4096 may cut an answer
short. The next model calls of the turn read it again, as long as the system
prompt and the tools it was given do not change: a `search_tools` that shows
more tools leaves out the thinking before it. Keep the API key only in the protected environment
file, never in Git or conversation history.

### Several models

The model of the `OPENSVC_AI_LLM_*` variables is the default, of ID
`default`. `OPENSVC_AI_MODELS` adds others, in the order the interfaces list
them after it, each with its own variables under `OPENSVC_AI_MODEL_<ID>_`,
`<ID>` the ID in capitals; the user chooses the model of each message:

```dotenv
OPENSVC_AI_LLM_LABEL=GPT Luna

OPENSVC_AI_MODELS=haiku,small
OPENSVC_AI_MODEL_HAIKU_LABEL=Claude Haiku
OPENSVC_AI_MODEL_HAIKU_PROTOCOL=messages
OPENSVC_AI_MODEL_HAIKU_BASE_URL=https://api.anthropic.com/v1
OPENSVC_AI_MODEL_HAIKU_MODEL=your-anthropic-model
OPENSVC_AI_MODEL_HAIKU_AUTH_MODE=api_key
OPENSVC_AI_MODEL_HAIKU_API_TOKEN=replace-me

OPENSVC_AI_MODEL_SMALL_LABEL=Mistral Small
OPENSVC_AI_MODEL_SMALL_PROTOCOL=chat_completions
OPENSVC_AI_MODEL_SMALL_BASE_URL=https://api.mistral.ai/v1
OPENSVC_AI_MODEL_SMALL_MODEL=mistral-small-latest
OPENSVC_AI_MODEL_SMALL_AUTH_MODE=bearer
OPENSVC_AI_MODEL_SMALL_API_TOKEN=replace-me
OPENSVC_AI_MODEL_SMALL_STORE=omit
```

An ID is a lowercase letter then up to 15 lowercase letters or digits, other
than `default`; 15 models at most besides the default. A model reads
`PROTOCOL`, `BASE_URL`, `MODEL`, `AUTH_MODE`, `AUTH_HEADER`, `API_TOKEN`,
`TIMEOUT`, `MAX_OUTPUT_TOKENS`, `REASONING_EFFORT` and `STORE` as the default
does, none of them from the default, and `LABEL`, the name the interfaces
show, its `MODEL` cut to 64 characters when unset. `API_TOKEN_FROM`, the ID of another model or
`default`, reads the key of that model, which has its own `API_TOKEN`, in
place of its own: two models of one provider share their key; the default
takes its own key only, and `OPENSVC_AI_LLM_API_TOKEN_FROM` prevents startup. A variable
under `OPENSVC_AI_MODEL_` that names a model not listed, or that no model
reads, prevents startup. The agent logs each model at startup: its ID, label,
model, host, protocol and authentication, never its key.

A conversation runs each of its turns on the model of its message, a turn
waiting on a confirmation resuming on the model it started on; on the default
when the operator removed that model. The audit lines `llm_usage` and
`llm_retried` name the `model_id` of each call. See
[Models](docs/api.md#models).

The agent serves the `om3` backend under `/v1/om3` and reaches its MCP only
through the local Unix socket `OPENSVC_AI_OM3_MCP_SOCKET`. It also serves the
`oc3` backend under `/v1/oc3` when `OPENSVC_AI_OC3_MCP_SOCKET` names the local
Unix socket of the collector MCP. Run each MCP on the agent host, typically as
resources of one OpenSVC service, and give the `opensvc-ai` user access to
its socket through its group. A socket need not exist when the agent starts.
Restrict network access to the agent port.

With `OPENSVC_AI_DOCS_URL`, the root of the OpenSVC book, the `om3` and
`oc3` backends offer the model `search_docs`, a search of the book: at
startup the agent reads its `versions.json`, the `llms.txt` of its latest
release line and the pages under `agent/` and the keyword history it lists,
and for `oc3` the pages under `collector/` too, from that host only, the
two books at once in 60 s at most, and holds the index of each backend in
memory, about 3 MiB for `om3` and 5 MiB for `oc3`. A
book that cannot be read at startup is read again on a search, every minute
at most, said in the log; the search answers meanwhile that it
cannot be read, the rest served. Every 15 minutes, on a search, the agent
reads `versions.json` and the `llms.txt` of the latest book again, and the
latest book when its build changed: a book deployed again is seen without a
restart. The book of an earlier release line, under its own path, is read
the first time a search asks for it. A mirror of the book serves its own
`versions.json` and `llms.txt`; see the
[client contract](docs/api.md#documentation).

With `OPENSVC_AI_CODE_URL`, the tar.gz archive of the om3 source code at a
git reference, `{ref}` in it, such as
`https://codeload.github.com/opensvc/om3/tar.gz/{ref}`, the `om3` and `oc3`
backends offer the model `search_code`, a search of the Go source code of
the daemon. On `om3` it searches by default the code of the version the
nodes of the cluster of the conversation run, the newest when they differ,
as `search_docs` takes the book of that version; on `oc3`, a fleet, the
latest code, at `OPENSVC_AI_CODE_REF`, `main` by default, read again every
6 hours; on both, the version the user names, a tag or a commit. The
archive of a version is read the first time a search asks for it, in
memory, and indexed by declaration, its tests and its generated code left
out: about 50 MB kept per version, 100 MB while one is indexed, three
versions kept or being read, the latest code always among them, two read at
once. A question searches the
code 6 times at most. A mirror serves the same archives at its own URL.

For browser clients, set `OPENSVC_AI_CORS_ALLOWED_ORIGINS` to comma-separated
webapp origins, or `*` to allow all origins. Empty by default. See the
[browser client guide](docs/webapp.md#cors) for examples and restrictions.

### Optional environment variables

| Variable | Default | Bounds |
| --- | --- | --- |
| `OPENSVC_AI_LISTEN_ADDR` | `127.0.0.1:8090` | explicit IP address and port 1-65535 |
| `OPENSVC_AI_CONVERSATION_DB_PATH` | `/var/lib/opensvc-ai-agent/conversations.db` | |
| `OPENSVC_AI_CONVERSATION_LIFETIME` | `168h` | `1h` to `8760h` |
| `OPENSVC_AI_FEEDBACK_RETENTION` | `4320h` (180 days) | `24h` to `26280h` |
| `OPENSVC_AI_FEEDBACK_ENABLED` | `true` | `true` or `false`: `false` refuses the feedback of the users and tells the clients not to offer it; see [Feedback](docs/api.md#feedback) |
| `OPENSVC_AI_CONVERSATION_MAX` | `4096` conversations for the instance | 1 to 1000000 |
| `OPENSVC_AI_CONVERSATION_MAX_PER_USER` | `128`, or the instance limit if lower | 1 to the instance limit |
| `OPENSVC_AI_CONVERSATION_MAX_DATABASE_MIB` | `256` | `32` to `1048576` |
| `OPENSVC_AI_CONVERSATION_MAX_USER_MIB` | an eighth of the database, at least `32` | `32` to the database size: the messages one user stores on a backend and cluster |
| `OPENSVC_AI_OC3_MCP_SOCKET` | unset: `oc3` not served | absolute path |
| `OPENSVC_AI_DOCS_URL` | unset: no documentation search | `https` URL of the root of the book, such as `https://book.opensvc.com/`; one naming its `llms.txt` is its directory |
| `OPENSVC_AI_CODE_URL` | unset: no code search | `https` URL of a tar.gz archive of the om3 source holding `{ref}`, such as `https://codeload.github.com/opensvc/om3/tar.gz/{ref}` |
| `OPENSVC_AI_CODE_REF` | `main` | git reference of the latest code, read by an `oc3` code search that names no version, or an `om3` one whose cluster version cannot be read |
| `OPENSVC_AI_CORS_ALLOWED_ORIGINS` | empty: no CORS | exact origins or `*` |
| `OPENSVC_AI_MAX_CONCURRENT_ASKS` | `4` | 1 to 128: the runs of the whole instance, every user, backend and cluster together |
| `OPENSVC_AI_MAX_CONCURRENT_ASKS_PER_USER` | `2`, or the instance limit if lower | 1 to the instance limit: the runs of one user of a backend and cluster at once |
| `OPENSVC_AI_SHUTDOWN_TIMEOUT` | `30s` | `1s` to `5m` |
| `OPENSVC_AI_AGENT_MAX_ITERATIONS` | `8` | 1 to 32 |
| `OPENSVC_AI_AGENT_MAX_TOOL_CALLS` | `16` | 1 to 32: the tools a question may run in all; see [Tool calls of a question](#tool-calls-of-a-question) |
| `OPENSVC_AI_AGENT_TIMEOUT` | `5m` | `1s` to `30m` |
| `OPENSVC_AI_TOOL_SEARCH_SCORE_RATIO` | `0.30` | `0` to `1`; `0` shows every search result |
| `OPENSVC_AI_TOOL_SEARCH_THRESHOLD` | `20` | `1` to `1024`, or `-1` to search only catalogs too large for one model request |
| `OPENSVC_AI_LLM_LABEL` | the model name, `OPENSVC_AI_LLM_MODEL`, cut to 64 characters | 1 to 64 printable characters: the name of the default model in the interfaces |
| `OPENSVC_AI_LLM_AUTH_HEADER` | `x-api-key` for `messages`, `api-key` otherwise | with `OPENSVC_AI_LLM_AUTH_MODE=api_key` only: the header of the key, a header name of at most 64 characters other than one the agent or the transport sets, such as `Authorization`, `Host` or `Expect` |
| `OPENSVC_AI_MODELS` | unset: the default model only | comma-separated model IDs; see [Several models](#several-models) |
| `OPENSVC_AI_LLM_TIMEOUT` | `2m` | any positive duration |
| `OPENSVC_AI_LLM_MAX_OUTPUT_TOKENS` | `4096` | 1 to 131072 |
| `OPENSVC_AI_LLM_REASONING_EFFORT` | unset: the model applies its own | `none`, `minimal`, `low`, `medium`, `high` or `xhigh`, as the model accepts; `responses` and `chat_completions` protocols only. With `responses`, an effort other than `none` asks for the reasoning of the model, encrypted (`include` `reasoning.encrypted_content`), which the next model calls of the turn read again. With `chat_completions`, a provider streaming its text as typed parts, as Mistral does when it reasons, is read by its text parts only: its reasoning is neither shown, stored nor given back to the model. A reasoning counts in `OPENSVC_AI_LLM_MAX_OUTPUT_TOKENS` with most providers: raise it, as an answer cut before its text fails the turn |
| `OPENSVC_AI_LLM_STORE` | `false`: with the `responses` and `chat_completions` protocols, each request sends `store` false, forbidding the provider to keep it; `messages` has no such field | `false`, or `omit` with the `chat_completions` protocol only, for a provider that refuses the field, such as Mistral. Left out, the retention policy of the provider applies, to check before: OpenAI stores by default the Chat Completions requests of new accounts. The agent logs it at startup |

Durations use the Go syntax, such as `90s` or `2h30m`. An invalid value
prevents startup.

### Tool calls of a question

Before raising `OPENSVC_AI_AGENT_MAX_TOOL_CALLS`:

- A model answer runs 8 tools at most, and the last iteration runs none: a
  question runs at most 8 × (`OPENSVC_AI_AGENT_MAX_ITERATIONS` − 1) tools, 56 by
  default. A model asking for one or two tools at a time reaches the bound of
  the iterations first: raise it too.
- Each result is read again by the next model calls of the question: more calls
  cost more tokens and time. Past the context window of the model, the size of
  a request or `OPENSVC_AI_AGENT_TIMEOUT`, the turn fails and its answer is
  lost.

Lowered while a turn waits for a confirmation, the bound refuses to resume a
turn that ran more: its action does not run, and the user asks again.

## Start

```bash
sudo -u opensvc-ai sh -c '
  set -a
  . /etc/opensvc-ai/agent-llm.env
  set +a
  exec /usr/local/libexec/opensvc-ai-agentd
'
```

For managed deployments, use an OpenSVC `app.simple` resource to launch the
binary with the same environment. The agent reads environment variables, not
the environment file itself; its launcher must load that file if used.

Check health using the hostname covered by the certificate:

```bash
curl https://agent.example.test:8090/health
```

Add `--cacert /path/to/ca.pem` if the agent uses a private CA.

## Use

The [client API](docs/api.md) lists the routes of each backend and how they
authenticate. Browser clients, such as the webapp, also follow the
[browser client guide](docs/webapp.md).

## Development

```bash
go fmt ./...
go test ./...
go vet ./...
go run honnef.co/go/tools/cmd/staticcheck@v0.7.0 ./...
```

The CI runs the same checks, plus module verification and a race-enabled test
run. `internal/llm/staticcheck.conf` keeps the capital letter of the provider
API names that start its error messages.
