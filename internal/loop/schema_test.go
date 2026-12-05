package loop

import (
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/assert"
)

type schemaFixture struct {
	What    string   `json:"what" jsonschema:"Which read."`
	Name    string   `json:"name,omitempty" jsonschema:"Optional name."`
	Count   int      `json:"count,omitempty"`
	Ratio   float64  `json:"ratio,omitempty"`
	Deep    bool     `json:"deep,omitempty" jsonschema:"Go deeper."`
	Tags    []string `json:"tags,omitempty" jsonschema:"Zero or more tags."`
	private string   //nolint:unused // an unexported field is not an argument
	Skipped string   `json:"-"`
}

// The advertised schema IS the struct: field order, names, types, prose and
// required-ness all come from declaration.
func TestGenerateSchemaMirrorsTheStruct(t *testing.T) {
	got := string(EnumSchema[schemaFixture](map[string][]string{"what": {"a", "b"}}))
	want := `{"type":"object","properties":{` +
		`"what":{"type":"string","description":"Which read.","enum":["a","b"]},` +
		`"name":{"type":"string","description":"Optional name."},` +
		`"count":{"type":"integer"},` +
		`"ratio":{"type":"number"},` +
		`"deep":{"type":"boolean","description":"Go deeper."},` +
		`"tags":{"type":"array","description":"Zero or more tags.","items":{"type":"string"}}` +
		`},"required":["what"],"additionalProperties":false}`
	assert.Equal(t, want, got)
	assert.True(t, json.Valid([]byte(got)))
}

// A map from a string to a scalar is an object whose every value has that type.
func TestGenerateSchemaOfAStringMap(t *testing.T) {
	type withEnv struct {
		Command string            `json:"command"`
		Env     map[string]string `json:"env,omitempty" jsonschema:"Variables."`
		Limits  map[string]int    `json:"limits,omitempty"`
	}
	got := string(GenerateSchema[withEnv]())
	want := `{"type":"object","properties":{` +
		`"command":{"type":"string"},` +
		`"env":{"type":"object","description":"Variables.","additionalProperties":{"type":"string"}},` +
		`"limits":{"type":"object","additionalProperties":{"type":"integer"}}` +
		`},"required":["command"],"additionalProperties":false}`
	assert.Equal(t, want, got)
	assert.True(t, json.Valid([]byte(got)))
}

// A struct with nothing required still advertises an empty list rather than
// omitting the key, so a consumer never has to tell "none" from "unstated".
func TestGenerateSchemaWithNothingRequired(t *testing.T) {
	type optional struct {
		X string `json:"x,omitempty"`
	}
	assert.Contains(t, string(GenerateSchema[optional]()), `"required":[]`)
}

// Every of these is a wiring mistake in the package that declares the tool. It
// fails at construction rather than on the call that reaches it. This is a
// tool advertised with a contract its handler does not honour is worse than a
// build that stops.
func TestGenerateSchemaPanicsOnAMisdeclaredArgument(t *testing.T) {
	type noTag struct{ Path string }
	type emptyName struct {
		Path string `json:","`
	}
	type unsupported struct {
		When struct{ At string } `json:"when"`
	}
	type mapOfLists struct {
		Env map[string][]string `json:"env"`
	}
	type mapByNumber struct {
		Env map[int]string `json:"env"`
	}
	type listOfStructs struct {
		Items []noTag `json:"items"`
	}
	assert.PanicsWithValue(t, "agentic: noTag.Path has no json tag; every argument field must name itself",
		func() { GenerateSchema[noTag]() })
	assert.PanicsWithValue(t, "agentic: emptyName.Path has an empty json name",
		func() { GenerateSchema[emptyName]() })
	assert.PanicsWithValue(t, "agentic: unsupported.When is struct { At string }, which has no tool-argument schema",
		func() { GenerateSchema[unsupported]() })
	assert.PanicsWithValue(t, "agentic: mapOfLists.Env is map[string][]string; a tool argument map must go from a string to a scalar",
		func() { GenerateSchema[mapOfLists]() })
	assert.PanicsWithValue(t, "agentic: mapByNumber.Env is map[int]string; a tool argument map must go from a string to a scalar",
		func() { GenerateSchema[mapByNumber]() })
	assert.PanicsWithValue(t, "agentic: listOfStructs.Items is []loop.noTag; a tool argument list must hold scalars",
		func() { GenerateSchema[listOfStructs]() })
	assert.PanicsWithValue(t, `agentic: cannot constrain unknown property "nope" on loop.schemaFixture`,
		func() { EnumSchema[schemaFixture](map[string][]string{"nope": {"x"}}) })
	assert.PanicsWithValue(t, "agentic: a tool's arguments must be a struct, got string",
		func() { GenerateSchema[string]() })
}
