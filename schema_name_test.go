package agentic

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

// The name gives the schema the new name gives, so a host that has not moved
// still builds.
func TestInferSchemaIsGenerateSchema(t *testing.T) {
	type args struct {
		Path string `json:"path"`
	}
	assert.JSONEq(t, string(GenerateSchema[args]()), string(InferSchema[args]()))
}
