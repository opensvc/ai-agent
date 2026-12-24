package config

import (
	"fmt"
	"math"
	"os"
	"strconv"
	"strings"
	"time"
)

const (
	DefaultAgentMaxIterations = 8
	maximumAgentMaxIterations = 32
	DefaultAgentMaxToolCalls  = 16
	// maximumAgentMaxToolCalls keeps a turn in the history of the next ones:
	// past some 50 results, even reduced to their markers, it is over the
	// budget of the compaction alone and is left out whole. It is also under
	// the steps of a turn the API shows, conversation.MaxDisplaySteps.
	maximumAgentMaxToolCalls = 32
	DefaultAgentTimeout      = 5 * time.Minute
	minimumAgentTimeout      = time.Second
	maximumAgentTimeout      = 30 * time.Minute
	maximumSearchThreshold   = 1024
)

type AgentConfig struct {
	MaxIterations int
	// MaxToolCalls is the tools a question may run in all.
	MaxToolCalls int
	Timeout      time.Duration
	// SearchThreshold is the largest MCP catalog shown whole to the model;
	// 0 keeps the default of the agent, a negative value never searches.
	SearchThreshold int
	// SearchScoreRatio is the share of the best score of a search under
	// which a result is not shown; 0 keeps the default of the agent, a
	// negative value shows every result.
	SearchScoreRatio float64
}

func LoadAgent() (AgentConfig, error) {
	return loadAgent(os.Getenv)
}

func loadAgent(getenv func(string) string) (AgentConfig, error) {
	config := AgentConfig{MaxIterations: DefaultAgentMaxIterations, MaxToolCalls: DefaultAgentMaxToolCalls, Timeout: DefaultAgentTimeout}
	if value := strings.TrimSpace(getenv("OPENSVC_AI_AGENT_MAX_ITERATIONS")); value != "" {
		maxIterations, err := strconv.Atoi(value)
		if err != nil || maxIterations <= 0 || maxIterations > maximumAgentMaxIterations {
			return AgentConfig{}, fmt.Errorf("parse OPENSVC_AI_AGENT_MAX_ITERATIONS %q: expected an integer between 1 and %d", value, maximumAgentMaxIterations)
		}
		config.MaxIterations = maxIterations
	}
	if value := strings.TrimSpace(getenv("OPENSVC_AI_AGENT_MAX_TOOL_CALLS")); value != "" {
		maxToolCalls, err := strconv.Atoi(value)
		if err != nil || maxToolCalls <= 0 || maxToolCalls > maximumAgentMaxToolCalls {
			return AgentConfig{}, fmt.Errorf("parse OPENSVC_AI_AGENT_MAX_TOOL_CALLS %q: expected an integer between 1 and %d", value, maximumAgentMaxToolCalls)
		}
		config.MaxToolCalls = maxToolCalls
	}
	if value := strings.TrimSpace(getenv("OPENSVC_AI_AGENT_TIMEOUT")); value != "" {
		timeout, err := time.ParseDuration(value)
		if err != nil || timeout < minimumAgentTimeout || timeout > maximumAgentTimeout {
			return AgentConfig{}, fmt.Errorf(
				"parse OPENSVC_AI_AGENT_TIMEOUT %q: expected a duration between %s and %s",
				value,
				minimumAgentTimeout,
				maximumAgentTimeout,
			)
		}
		config.Timeout = timeout
	}
	if value := strings.TrimSpace(getenv("OPENSVC_AI_TOOL_SEARCH_THRESHOLD")); value != "" {
		threshold, err := strconv.Atoi(value)
		if err != nil || threshold < -1 || threshold == 0 || threshold > maximumSearchThreshold {
			return AgentConfig{}, fmt.Errorf("parse OPENSVC_AI_TOOL_SEARCH_THRESHOLD %q: expected an integer between 1 and %d, or -1 to never search", value, maximumSearchThreshold)
		}
		config.SearchThreshold = threshold
	}
	if value := strings.TrimSpace(getenv("OPENSVC_AI_TOOL_SEARCH_SCORE_RATIO")); value != "" {
		ratio, err := strconv.ParseFloat(value, 64)
		if err != nil || math.IsNaN(ratio) || ratio < 0 || ratio > 1 {
			return AgentConfig{}, fmt.Errorf("parse OPENSVC_AI_TOOL_SEARCH_SCORE_RATIO %q: expected a number between 0 and 1, 0 to show every result", value)
		}
		config.SearchScoreRatio = ratio
		if ratio == 0 {
			config.SearchScoreRatio = -1
		}
	}
	return config, nil
}
