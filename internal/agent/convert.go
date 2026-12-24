package agent

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"strings"

	"github.com/modelcontextprotocol/go-sdk/mcp"
	"github.com/opensvc/ai-agent/internal/llm"
)

// The bounds of the tool calls: an answer of the model asking for more than
// maxToolCallsPerTurn, or a question running more than Config.MaxToolCalls,
// runs none of the calls of that answer, each answered with the bound.
const (
	maxToolCallsPerTurn     = 8
	maxToolArguments        = 256 << 10
	maxToolResult           = 1 << 20
	maxToolNameBytes        = 128
	maxToolDescriptionBytes = 4 << 10
	maxToolInputSchemaBytes = 256 << 10
	// maxModelToolCatalogBytes bounds the tools of one model request, not
	// the catalog: a larger catalog is searched.
	maxModelToolCatalogBytes = 1 << 20
)

// toolBytes is the size of a tool in a model request.
func toolBytes(tool llm.Tool) int {
	return len(tool.Name) + len(tool.Description) + len(tool.InputSchema)
}

func convertTools(tools []*mcp.Tool) ([]llm.Tool, map[string]struct{}, error) {
	converted := make([]llm.Tool, 0, len(tools))
	names := make(map[string]struct{}, len(tools))
	for index, tool := range tools {
		if tool == nil {
			return nil, nil, fmt.Errorf("MCP tool %d is nil", index)
		}
		if len(tool.Name) > maxToolNameBytes {
			return nil, nil, fmt.Errorf("MCP tool %d name exceeds %d bytes", index, maxToolNameBytes)
		}
		if len(tool.Description) > maxToolDescriptionBytes {
			return nil, nil, fmt.Errorf("MCP tool %d description exceeds %d bytes", index, maxToolDescriptionBytes)
		}
		if _, exists := names[tool.Name]; exists {
			return nil, nil, fmt.Errorf("MCP tool name %q is duplicated", tool.Name)
		}
		schema, err := json.Marshal(tool.InputSchema)
		if err != nil {
			return nil, nil, fmt.Errorf("encode MCP tool %q input schema: %w", tool.Name, err)
		}
		if len(schema) > maxToolInputSchemaBytes {
			return nil, nil, fmt.Errorf("MCP tool %d input schema exceeds %d bytes", index, maxToolInputSchemaBytes)
		}
		names[tool.Name] = struct{}{}
		converted = append(converted, llm.Tool{
			Name:        tool.Name,
			Description: tool.Description,
			InputSchema: schema,
		})
	}
	validationRequest := llm.Request{
		Messages: []llm.Message{{Role: llm.RoleUser, Text: "validate MCP tools"}},
		Tools:    converted,
	}
	if err := validationRequest.Validate(); err != nil {
		return nil, nil, fmt.Errorf("validate MCP tools: %w", err)
	}
	return converted, names, nil
}

func decodeToolArguments(call llm.ToolCall) (map[string]any, error) {
	if len(call.Arguments) > maxToolArguments {
		return nil, fmt.Errorf("tool %q arguments exceed %d bytes", call.Name, maxToolArguments)
	}
	decoder := json.NewDecoder(bytes.NewReader(call.Arguments))
	decoder.UseNumber()
	var arguments map[string]any
	if err := decoder.Decode(&arguments); err != nil {
		return nil, fmt.Errorf("decode tool %q arguments: %w", call.Name, err)
	}
	if arguments == nil {
		return nil, fmt.Errorf("decode tool %q arguments: expected a JSON object", call.Name)
	}
	if err := decoder.Decode(&struct{}{}); err != io.EOF {
		return nil, fmt.Errorf("decode tool %q arguments: trailing JSON data", call.Name)
	}
	return arguments, nil
}

func encodeToolResult(result *mcp.CallToolResult) (json.RawMessage, error) {
	if result == nil {
		return nil, fmt.Errorf("MCP tool returned a nil result")
	}
	content := result.Content
	if content == nil {
		content = []mcp.Content{}
	}
	// isError is kept as the MCP gives it, false included: a client, and the
	// model, tell a refusal of the tool by it rather than by a missing
	// structured content.
	payload := struct {
		Content           []mcp.Content `json:"content"`
		StructuredContent any           `json:"structuredContent,omitempty"`
		IsError           bool          `json:"isError"`
	}{
		Content:           content,
		StructuredContent: result.StructuredContent,
		IsError:           result.IsError,
	}
	if structured, ok := duplicatedStructuredContent(result); ok {
		payload.Content, payload.StructuredContent = []mcp.Content{}, structured
	}
	data, err := json.Marshal(payload)
	if err != nil {
		return nil, fmt.Errorf("encode MCP tool result: %w", err)
	}
	if len(data) > maxToolResult {
		return nil, fmt.Errorf("MCP tool result exceeds %d bytes", maxToolResult)
	}
	return data, nil
}

// duplicatedStructuredContent returns the exact text of a result whose only
// content is a text holding its structured content, as the MCP SDK adds for
// the clients that do not read structured content: the model then receives
// the structured content once, in the bytes the server wrote, instead of
// twice. A text with annotations or metadata, several contents, or a text
// that differs in any value, such as an integer the decoded structured
// content no longer holds exactly, keeps both forms. The result itself is
// not changed.
func duplicatedStructuredContent(result *mcp.CallToolResult) (json.RawMessage, bool) {
	if result.StructuredContent == nil || len(result.Content) != 1 {
		return nil, false
	}
	text, ok := result.Content[0].(*mcp.TextContent)
	if !ok || text.Annotations != nil || len(text.Meta) != 0 {
		return nil, false
	}
	// The text is decoded with its numbers as written, never as float64.
	decoder := json.NewDecoder(strings.NewReader(text.Text))
	decoder.UseNumber()
	var value any
	if err := decoder.Decode(&value); err != nil {
		return nil, false
	}
	if err := decoder.Decode(&struct{}{}); !errors.Is(err, io.EOF) {
		return nil, false
	}
	fromText, err := json.Marshal(value)
	if err != nil {
		return nil, false
	}
	fromStructured, err := json.Marshal(result.StructuredContent)
	if err != nil || !bytes.Equal(fromText, fromStructured) {
		return nil, false
	}
	compact := bytes.Buffer{}
	if err := json.Compact(&compact, []byte(text.Text)); err != nil {
		return nil, false
	}
	return compact.Bytes(), true
}
