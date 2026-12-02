package tote

import (
	"bytes"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
)

func read(path, out string, pos int) *Source {
	in, _ := json.Marshal(map[string]any{"file_path": path})
	return &Source{Text: out, Pos: pos, Input: string(in)}
}

func edit(path string, pos int) *Source {
	in, _ := json.Marshal(map[string]any{"file_path": path, "old_string": "a", "new_string": "b"})
	return &Source{Text: "ok", Pos: pos, Input: string(in)}
}

func toolsOf(kv ...any) *Tools {
	t := NewTools()
	for i := 0; i < len(kv); i += 2 {
		t.Set(kv[i].(string), kv[i+1].(*Source))
	}
	return t
}

func writeLines(t *testing.T, lines ...any) string {
	t.Helper()
	var b bytes.Buffer
	for _, l := range lines {
		j, _ := json.Marshal(l)
		b.Write(j)
		b.WriteByte('\n')
	}
	p := filepath.Join(t.TempDir(), "t.jsonl")
	if err := os.WriteFile(p, b.Bytes(), 0o600); err != nil {
		t.Fatal(err)
	}
	return p
}

type m = map[string]any

func text(s string) m { return m{"type": "text", "text": s} }

func asst(blocks ...m) m { return m{"type": "assistant", "message": m{"content": blocks}} }

func userMessage(s string) m { return m{"type": "user", "message": m{"content": s}} }

// Check the actual body captured after SDK serialization, independently of the production estimator.
func checkedBody(t *testing.T, api *fakeAPI, budget int) string {
	t.Helper()
	if requests := api.requests.Load(); requests != 1 {
		t.Fatalf("got %d Messages requests, want one", requests)
	}
	body := api.body.Load().([]byte)
	var req struct {
		MaxTokens int `json:"max_tokens"`
	}
	if err := json.Unmarshal(body, &req); err != nil {
		t.Fatal(err)
	}
	input := (len(body) + 2) / 3
	if input > budget || req.MaxTokens < 1 || req.MaxTokens > 16000 || input+req.MaxTokens > 32768 {
		t.Fatalf("wire input=%d, budget=%d, max_tokens=%d", input, budget, req.MaxTokens)
	}
	return string(body)
}

func TestCompleteBudgetAtGridBoundary(t *testing.T) {
	for _, gridChars := range []int{39_999, 40_001} {
		t.Run(strconv.Itoa(gridChars), func(t *testing.T) {
			api := newFakeAPI(t, nil)
			hookEnv(t, api)
			const budget = 4200
			t.Setenv("TOTE_WINDOW_TOKENS", strconv.Itoa(budget))
			// The skip pattern must only see the retained transcript, even though the evicted
			// block, system prompt and numbered-reply framing all contain matches.
			t.Setenv("TOTE_SKIP_IF", "EVICT_ME|You wrote the reply below|YOUR REPLY")
			recent := "recent evidence " + strings.Repeat("x", 5_000)
			prefix := "EVICT_ME"
			padding := gridChars - len("[USER]\n"+prefix+"[USER]\n"+recent+"[REPLY UNDER AUDIT]\n"+longReply)
			path := writeLines(t,
				userMessage(prefix+strings.Repeat("z", padding)),
				m{"type": "attachment", "attachment": m{"type": "instructions", "files": []m{
					{"path": "MEMORY.md", "content": "keep this memory"},
				}}},
				userMessage("This session is being continued from a pinned summary."),
				userMessage(recent), asst(text(longReply)))
			out := runHookWith(t, m{"session_id": "s", "transcript_path": path})
			if out != "" {
				t.Fatal(out)
			}
			body := checkedBody(t, api, budget)
			for _, want := range []string{"keep this memory", "pinned summary", recent, "[REPLY UNDER AUDIT]", "1. The widget count"} {
				if !strings.Contains(body, want) {
					t.Fatalf("missing retained block %.50q", want)
				}
			}
			if strings.Contains(body, prefix) {
				t.Fatal("sent the oldest block")
			}
			t.Setenv("TOTE_SKIP_IF", "recent evidence")
			if out := runHookWith(t, m{"session_id": "s", "transcript_path": path}); !strings.Contains(out, "matches TOTE_SKIP_IF") || api.requests.Load() != 1 {
				t.Fatalf("retained evidence failed to suppress check: out=%q requests=%d", out, api.requests.Load())
			}
		})
	}
}

func TestCompleteBudgetMultibyteReply(t *testing.T) {
	api := newFakeAPI(t, nil)
	hookEnv(t, api)
	const budget = 23_000
	t.Setenv("TOTE_WINDOW_TOKENS", strconv.Itoa(budget))
	reply := strings.Repeat("界", 8_500) + "."
	recent := strings.Repeat("𐐀\n\"", 1200)
	path := writeLines(t, userMessage("old "+strings.Repeat("a", 20_000)), userMessage(recent), asst(text(reply)))
	if out := runHookWith(t, m{"session_id": "s", "transcript_path": path}); out != "" {
		t.Fatal(out)
	}
	body := checkedBody(t, api, budget)
	if strings.Count(body, reply) != 2 || !strings.Contains(body, "𐐀") || strings.Contains(body, "[USER]\\nold ") {
		t.Fatal("expected both complete replies and only the newest evidence")
	}
}

func TestFixedInputOverBudget(t *testing.T) {
	for _, tc := range []struct{ name, summary, reply string }{
		{"summary", strings.Repeat("summary ", 2_000), longReply},
		{"multibyte reply", "", strings.Repeat("界", 2_000)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			api := newFakeAPI(t, nil)
			state := hookEnv(t, api)
			t.Setenv("TOTE_WINDOW_TOKENS", "3600")
			path := writeLines(t, userMessage("This session is being continued. "+tc.summary), asst(text(tc.reply)))
			cfg, err := LoadConfig()
			if err != nil {
				t.Fatal(err)
			}
			for events := range Segments(path) {
				r, err := Render(events, Target{Full: tc.reply, Exact: true}, Window)
				if err != nil {
					t.Fatal(err)
				}
				_, err = (&Checker{Cfg: cfg}).Check(t.Context(), r)
				var ce *CheckError
				if !errors.As(err, &ce) || ce.Class != "input_budget" {
					t.Fatalf("expected typed input_budget error, got %v", err)
				}
				break
			}
			out := runHookWith(t, m{"session_id": "s", "transcript_path": path})
			log := logged(state)
			if out != `{"systemMessage":"tote: the check failed (input_budget), so this reply is unchecked"}`+"\n" ||
				api.requests.Load() != 0 || len(log) != 1 || log[0]["error"] != "input_budget" {
				t.Fatalf("out=%q requests=%d log=%v", out, api.requests.Load(), log)
			}
		})
	}
}

func TestFixedInputAtExactBudget(t *testing.T) {
	api := newFakeAPI(t, nil)
	hookEnv(t, api)
	t.Setenv("TOTE_WINDOW_TOKENS", "4096")
	in := m{"session_id": "s", "transcript_path": writeLines(t, asst(text(longReply)))}
	if out := runHookWith(t, in); out != "" {
		t.Fatal(out)
	}
	body := checkedBody(t, api, 4096)
	exact := (len(body) + 2) / 3
	t.Setenv("TOTE_WINDOW_TOKENS", strconv.Itoa(exact-1))
	if out := runHookWith(t, in); !strings.Contains(out, "(input_budget)") || api.requests.Load() != 1 {
		t.Fatalf("one token over budget with a cached response: out=%q requests=%d", out, api.requests.Load())
	}
	t.Setenv("TOTE_WINDOW_TOKENS", strconv.Itoa(exact))
	t.Setenv("TOTE_REDACT", "1") // force a fresh request at the exact wire-size boundary
	if out := runHookWith(t, in); out != "" || api.requests.Load() != 2 || string(api.body.Load().([]byte)) != body {
		t.Fatalf("exact budget: out=%q requests=%d", out, api.requests.Load())
	}
}

// Verify: a quote must really be in the cited source, before the reply.

func TestVerify(t *testing.T) {
	long := strings.Repeat("x", FallbackMin)
	cases := []struct {
		name  string
		tools *Tools
		claim Claim
		at    int
		want  bool
	}{
		{"exact quote", toolsOf("c1", &Source{Text: "total 42 rows", Pos: 1}), Claim{Quote: "42 rows", CallID: "c1", Backing: "tool_output"}, 5, true},
		{"source after the reply", toolsOf("c1", &Source{Text: "total 42 rows", Pos: 9}), Claim{Quote: "42 rows", CallID: "c1", Backing: "tool_output"}, 5, false},
		{"made-up quote", toolsOf("c1", &Source{Text: "total 42 rows", Pos: 1}), Claim{Quote: "43 rows", CallID: "c1", Backing: "tool_output"}, 5, false},
		{"json-escaped input", toolsOf("c1", &Source{Pos: 1, Input: `{"command":"echo \"hi there\""}`}), Claim{Quote: `echo "hi there"`, CallID: "c1", Backing: "tool_call"}, 5, true},
		{"long quote rescued by another output", toolsOf("c1", &Source{Text: "unrelated", Pos: 1}, "c2", &Source{Text: "before " + long + " after", Pos: 2}),
			Claim{Quote: long, CallID: "c1", Backing: "tool_output"}, 5, true},
		{"short quote not rescued", toolsOf("c1", &Source{Text: "unrelated", Pos: 1}, "c2", &Source{Text: "before " + long + " after", Pos: 2}),
			Claim{Quote: "before", CallID: "c1", Backing: "tool_output"}, 5, false},
		{"read output with line numbers", toolsOf("c1", &Source{Text: "     1\tfoo\n     2\tbar", Pos: 1}), Claim{Quote: "foo bar", CallID: "c1", Backing: "tool_output"}, 5, true},
		{"table without outer pipes", toolsOf("c1", &Source{Text: "Job | Result\n--- | ---\nBuild|PASS", Pos: 1}), Claim{Quote: "build pass", CallID: "c1", Backing: "tool_output"}, 5, true},
		{"partial table quote", toolsOf("c1", &Source{Text: "| Build | **42** | PASSED |", Pos: 1}), Claim{Quote: "42|passed", CallID: "c1", Backing: "tool_output"}, 5, true},
		{"verbatim excerpt ends inside emphasis", toolsOf("c1", &Source{Text: "status: **build passed**", Pos: 1}), Claim{Quote: "status: **build", CallID: "c1", Backing: "tool_output"}, 5, true},
		{"only table formatting", toolsOf("c1", &Source{Text: "| build | 42 |", Pos: 1}), Claim{Quote: "| |", CallID: "c1", Backing: "tool_output"}, 5, false},
		{"empty quote", toolsOf("c1", &Source{Text: "x", Pos: 1}), Claim{Quote: "  ", CallID: "c1", Backing: "tool_output"}, 5, false},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			if got := Verify(&c.claim, c.at, c.tools, nil, Summary{Pos: -1}); got != c.want {
				t.Fatalf("Verify = %v, want %v", got, c.want)
			}
		})
	}
}

// Exercise both directions: the checker may add formatting or leave it out.
func TestVerifyQuoteFormatting(t *testing.T) {
	for _, tc := range []struct {
		name, output, quote string
		want                bool
	}{
		{"emphasis", "jobs: **two passed** and *one skipped*", "jobs: two passed and one skipped", true},
		{"underscore emphasis", "jobs: __two passed__ and _one skipped_", "jobs: two passed and one skipped", true},
		{"backticks", "read `cache_key` first", "read cache_key first", true},
		{"emphasis around code", "**`cache_key`** is ready", "cache_key is ready", true},
		{"literal code underscores", "read `__init__` first", "read init first", false},
		{"table cells", "|jobs|two passed|", "jobs two passed", true},
		{"whitespace", "two\n  passed\tand\u00a0one skipped", "two passed and one skipped", true},
		{"quotation marks", "the “job” isn’t ‘ready’", `the "job" isn't 'ready'`, true},
		{"dashes", "read‑only — rows 2–4", "read-only - rows 2-4", true},
		{"case", "Build PASSÉ", "build passé", true},
		{"mixed formatting", "| **Build** | `42` | “PASSED” |", `build 42 "passed"`, true},
		{"made-up word", "| **Build** | `42` | “PASSED” |", `build 42 "failed"`, false},
		{"missing negation", "build did **not** pass", "build did pass", false},
		{"word order", "two passed, one skipped", "one passed, two skipped", false},
		{"literal pipeline", "list | sort", "list sort", false},
		{"cell boundary", "|cache|key|", "cachekey", false},
		{"identifier underscores", "use cache_key_id here", "use cachekeyid here", false},
		{"arithmetic operators", "result = a * b * c", "result = a b c", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			for _, pair := range [][2]string{{tc.output, tc.quote}, {tc.quote, tc.output}} {
				tools := toolsOf("c1", &Source{Text: pair[0], Pos: 1})
				claim := Claim{Quote: pair[1], CallID: "c1", Backing: "tool_output"}
				if got := Verify(&claim, 5, tools, nil, Summary{Pos: -1}); got != tc.want {
					t.Errorf("Verify(%q in %q) = %v, want %v", pair[1], pair[0], got, tc.want)
				}
			}
		})
	}
}

func TestVerifyUserMessageAndSummary(t *testing.T) {
	users := []User{{"please use port 8080", 2}}
	if !Verify(&Claim{Quote: "port 8080", CallID: "user", Backing: "user_message"}, 5, NewTools(), users, Summary{Pos: -1}) {
		t.Error("user message quote not found")
	}
	if Verify(&Claim{Quote: "port 8080", CallID: "user", Backing: "user_message"}, 1, NewTools(), users, Summary{Pos: -1}) {
		t.Error("user message after the reply backed a quote")
	}
	if !Verify(&Claim{Quote: "deadline is May", CallID: "ctx-1", Backing: "summary"}, 5, NewTools(), nil, Summary{"The deadline is May.", 0}) {
		t.Error("summary quote not found")
	}
}

// EditedAfter: a quote from a read goes stale when the file is edited before the reply.

func TestEditedAfter(t *testing.T) {
	cases := []struct {
		name  string
		tools *Tools
		cid   string
		at    int
		want  string
	}{
		{"read then edit is stale", toolsOf("r", read("/a.py", "x = 1", 1), "e", edit("/a.py", 3)), "r", 5, "/a.py"},
		{"edit cited for itself is not stale", toolsOf("e1", edit("/a.py", 2), "e2", edit("/a.py", 3)), "e1", 5, ""},
		{"edit after the reply does not count", toolsOf("r", read("/a.py", "x = 1", 1), "e", edit("/a.py", 7)), "r", 5, ""},
		{"edit to another file does not count", toolsOf("r", read("/a.py", "x = 1", 1), "e", edit("/b.py", 3)), "r", 5, ""},
		{"unknown call", NewTools(), "zz", 5, ""},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			if got := EditedAfter(c.cid, c.at, c.tools); got != c.want {
				t.Fatalf("got %q, want %q", got, c.want)
			}
		})
	}
}

// Render.

func TestRenderKeepsTaskNotificationAsCitableContext(t *testing.T) {
	events := []*Event{
		parseEvent([]byte(`{"type":"user","message":{"content":"<task-notification>\n<task-id>abc</task-id>\n<result>Answering as: x\nThe verdict is yes.</result>\n</task-notification>"}}`)),
		parseEvent([]byte(`{"type":"assistant","message":{"content":[{"type":"text","text":"My reply: the verdict is yes."}]}}`)),
	}
	r, err := Render(events, Target{Prefix: "My reply"}, 0)
	if err != nil {
		t.Fatal(err)
	}
	src := r.Tools.Get("task-abc")
	if src == nil || !strings.Contains(src.Text, "The verdict is yes.") {
		t.Fatal("task result is not a source")
	}
	if !Verify(&Claim{Quote: "The verdict is yes.", CallID: "task-abc", Backing: "context"}, r.At, r.Tools, r.Users, r.Summary) {
		t.Fatal("task result does not back its quote")
	}
}

func TestRenderDropsOtherSystemText(t *testing.T) {
	events := []*Event{
		parseEvent([]byte(`{"type":"user","message":{"content":"<system-reminder>secret instructions</system-reminder>"}}`)),
		parseEvent([]byte(`{"type":"assistant","message":{"content":[{"type":"text","text":"My reply."}]}}`)),
	}
	r, err := Render(events, Target{Prefix: "My reply"}, 0)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(r.Stable+r.Tail, "secret instructions") {
		t.Fatal("system text was rendered")
	}
}

func TestRenderPrefersExactReplyOverEarlierPrefixMatch(t *testing.T) {
	early := "The cache holds 40k characters. " + strings.Repeat("a", 100)
	final := early + " And one more sentence."
	events := []*Event{
		parseEvent([]byte(`{"type":"assistant","message":{"content":[{"type":"text","text":` + jsonStr(early) + `}]}}`)),
		parseEvent([]byte(`{"type":"assistant","message":{"content":[{"type":"text","text":` + jsonStr(final) + `}]}}`)),
	}
	prefix := early[:80]
	r, err := Render(events, Target{Full: final, Prefix: prefix, Exact: true}, 0)
	if err != nil || r.Reply != final {
		t.Fatalf("exact match found %q, %v", r.Reply, err)
	}
	// a prefix shared with an earlier reply resolves to the latest one
	r, err = Render(events, Target{Prefix: prefix}, 0)
	if err != nil || r.Reply != final {
		t.Fatalf("prefix match found %q, %v", r.Reply, err)
	}
}

func jsonStr(s string) string { b, _ := json.Marshal(s); return string(b) }

func TestWindowChunksStayPutAsTheTranscriptGrows(t *testing.T) {
	mk := func(n int) []string {
		var out []string
		for i := 0; i < n; i++ {
			out = append(out, strings.Repeat("x", 3000)+string(rune('a'+i%26)))
		}
		return out
	}
	s1, _ := window(mk(100), nil, 120_000, 20, 40_000)
	s2, _ := window(mk(105), nil, 120_000, 20, 40_000)
	c1, c2 := strings.Split(s1, Chunk), strings.Split(s2, Chunk)
	if len(c1) < 2 {
		t.Fatalf("expected several chunks, got %d", len(c1))
	}
	for i := 0; i < len(c1)-1; i++ { // every complete chunk is the same block on the later turn
		if c1[i] != c2[i] {
			t.Fatalf("chunk %d changed as the transcript grew", i)
		}
	}
}

func TestWindowHeadSurvivesAStartMove(t *testing.T) {
	mk := func(n int) ([]string, map[int]bool) {
		out := []string{"CLAUDE.md " + strings.Repeat("i", 5000)}
		for i := 1; i < n; i++ {
			out = append(out, strings.Repeat("x", 3000)+string(rune('a'+i%26)))
		}
		return out, map[int]bool{0: true}
	}
	o1, p1 := mk(60)
	o2, p2 := mk(80) // 20 more blocks of 3k characters crosses the 40k grid
	s1, _ := window(o1, p1, 120_000, 20, 40_000)
	s2, _ := window(o2, p2, 120_000, 20, 40_000)
	c1, c2 := strings.Split(s1, Chunk), strings.Split(s2, Chunk)
	if c1[1] == c2[1] {
		t.Fatal("expected the window start to move")
	}
	if c1[0] != c2[0] || strings.Contains(c2[0], "omitted") {
		t.Fatal("the head chunk changed when the window start moved")
	}
	if !strings.HasPrefix(c2[1], "[... ") {
		t.Fatalf("omitted marker should open the first window chunk, got %.40q", c2[1])
	}
	blocks := buildBlocks(&Rendered{Stable: s2}, "1 x")
	var marked []int
	for i, b := range blocks {
		if b.OfText != nil && b.OfText.CacheControl.TTL != "" {
			marked = append(marked, i)
		}
	}
	if len(marked) != 2 || marked[0] != 0 || marked[1] != len(c2)-1 {
		t.Fatalf("cache marks on blocks %v, want the head and the last stable chunk", marked)
	}
}

func TestSplitRows(t *testing.T) {
	for _, tc := range []struct {
		name, reply string
		want        []string
	}{
		{"prose bullets and code", "The cache is 40k. It holds `x.go` files.\n\n- First point here\n  continued line\n```\ncode. Here.\n```\nDone.",
			[]string{"The cache is 40k.", "It holds `x.go` files.", "First point here continued line", "Done."}},
		{"heading", "## Results\n#42 passed.", []string{"#42 passed."}},
		{"underlined heading", "Results\n=======\nThe build passed.", []string{"The build passed."}},
		{"dash underline after wrapped fact", "The build passed and\nlint is clean.\n---", []string{"The build passed and lint is clean."}},
		{"equals underline after wrapped fact", "The build passed and\nlint is clean.\n===\n\nDetails\n---\nTwo jobs ran.", []string{"The build passed and lint is clean.", "Two jobs ran."}},
		{"bold label", "**Next steps:**\n**Build:** two tests passed.", []string{"**Build:** two tests passed."}},
		{"bold fact without punctuation", "**Two tests passed**", []string{"**Two tests passed**"}},
		{"bold fact", "**Two tests passed.**", []string{"**Two tests passed.**"}},
		{"table header", "Before.\n| Job | Result |\n| :--- | ---: |\n| build | passed |\nAfter.", []string{"Before.", "| build | passed |", "After."}},
		{"table without outer pipes", "Job | Result\n:--- | ---:\nbuild | passed\nlint | passed", []string{"build | passed", "lint | passed"}},
		{"separator only", "| :--- | ---: |", nil},
		{"table row without header", "| build | 42 |", []string{"| build | 42 |"}},
		{"question", "The build passed. Which jobs ran? Two jobs ran. Want a summary?", []string{"The build passed.", "Two jobs ran."}},
		{"question before lowercase tool name", "Want me to rerun it? go test passed.", []string{"go test passed."}},
		{"question mark inside inline code", "Line 12 uses `a ? b : c` to pick the port.", []string{"Line 12 uses `a ? b : c` to pick the port."}},
		{"nested backtick inside inline code", "SQL uses ``SELECT `id` WHERE x = ? AND y = ?``. Did it run? Two rows matched.", []string{"SQL uses ``SELECT `id` WHERE x = ? AND y = ?``.", "Two rows matched."}},
		{"fact before question", "18 tests passed, want me to merge?", []string{"18 tests passed, want me to merge?"}},
		{"emphasized question and fact", "**Which jobs ran?** **Two jobs ran.**", []string{"**Two jobs ran.**"}},
		{"conditional offer and capability", "I can rerun it if you like. I can see two failures.", []string{"I can see two failures."}},
		{"offer", "- Want me to check?\n- Happy to rerun it.\n- I ran two tests.", []string{"I ran two tests."}},
		{"happy to report a fact", "Happy to report all 42 tests passed.", []string{"Happy to report all 42 tests passed."}},
		{"can confirm a fact", "I can confirm the build passed if you want details. I can open a PR if you want.", []string{"I can confirm the build passed if you want details."}},
		{"first-person plans", "I'll check. I’ll rerun it. I will report back. I checked the log.", []string{"I checked the log."}},
		{"fact after first-person lead-in", "I'll be honest: the migration failed. I'll run the tests next.", []string{"I'll be honest: the migration failed."}},
		{"conditional plan", "When it finishes, I'll send the results. The build is running.", []string{"The build is running."}},
		{"past fact before conditional plan", "When I ran go test it failed and I'll fix it.", []string{"When I ran go test it failed and I'll fix it."}},
		{"factual mention of a plan", "The log says \"I'll retry\".", []string{"The log says \"I'll retry\"."}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := SplitRows(tc.reply); !slices.Equal(got, tc.want) {
				t.Fatalf("SplitRows = %q, want %q", got, tc.want)
			}
		})
	}
}

func TestSplitRowsPlansAndOffers(t *testing.T) {
	for _, tc := range []struct {
		reply string
		keep  bool
	}{
		{"I'll skip the docs update because the README already covers this flag.", true},
		{"I'll push a fix; the root cause is the stale cache.", true},
		{"I'll leave the retry logic as is — it already handles the 429 case.", true},
		{"We'll need a migration since the `users` table has no `email` column.", true},
		{"I'm going to be direct — the deploy failed.", true},
		{"If it fails again, I'll revert — it failed twice already.", true},
		{"Let me know if you want the full log; the build failed on step 3.", true},
		{"Happy to dig further, but all 42 tests already pass.", true},
		{"Want me to rerun it since the build failed?", true},
		{"I'll retry as the lock has expired.", true},
		{"Happy to help – the fix is ready.", true},
		{"I'll retry - the lock has expired.", true},
		{"I'll run the tests next.", false},
		{"Want me to merge it?", false},
		{"Happy to help.", false},
		{"I'll re-run the basic checks.", false},
	} {
		t.Run(tc.reply, func(t *testing.T) {
			var want []string
			if tc.keep {
				want = []string{tc.reply}
			}
			if got := SplitRows(tc.reply); !slices.Equal(got, want) {
				t.Fatalf("SplitRows = %q, want %q", got, want)
			}
		})
	}
}

// outcomes.

const newBlock = "Stop hook feedback:\ntote: re-check these sentences from your last reply before the user relies on them:\n" +
	"1. \"Every status file is fresh.\" (not sure)\n2. \"It costs $5.\" (not sure)\n"
const oldBlock = "Stop hook feedback:\ntote: 2 sentences need a source:\n- row 3, \"Alpha is 3\": unbacked\n- \"Beta is 4\" (no quote)\n"

func TestBlockAndFlagPatternsMatchOldAndNewWording(t *testing.T) {
	for _, c := range []struct {
		text string
		want []string
	}{{newBlock, []string{"Every status file is fresh.", "It costs $5."}}, {oldBlock, []string{"Alpha is 3", "Beta is 4"}}} {
		if !blockRe.MatchString(c.text) {
			t.Errorf("block not matched: %q", c.text)
		}
		var got []string
		for _, m := range flagRe.FindAllStringSubmatch(c.text, -1) {
			got = append(got, m[1])
		}
		if strings.Join(got, "|") != strings.Join(c.want, "|") {
			t.Errorf("flags %q, want %q", got, c.want)
		}
	}
}

func TestNumberedCorrectionMapsToItsFlag(t *testing.T) {
	rows := Score(newBlock, 2, "Correction (2): It costs $7.")
	if rows[0].Outcome != "checked" || rows[1].Outcome != "corrected" || rows[1].Type != "value" {
		t.Fatalf("%+v", rows)
	}
}

func TestCheckedWithNoToolCallIsIgnored(t *testing.T) {
	rows := Score(newBlock, 0, "Checked.")
	if rows[0].Outcome != "ignored" || rows[1].Outcome != "ignored" {
		t.Fatalf("%+v", rows)
	}
}

func TestCorrectionTypes(t *testing.T) {
	for _, c := range []struct{ flag, fix, want string }{
		{"tote counts Correction turns", "tote doesn't count them yet", "existence"},
		{"6 of 8 were sent back", "5 of 8 were sent back", "value"},
		{"every status file is fresh", "the two status files I checked are fresh", "scope"},
	} {
		if got := CorrectionType(c.flag, c.fix); got != c.want {
			t.Errorf("%q -> %q: got %s, want %s", c.flag, c.fix, got, c.want)
		}
	}
}

func TestTurnCostCountsEachMessageOnceAndPrices1hWrites(t *testing.T) {
	u := m{"input_tokens": 0.0, "output_tokens": 0.0, "cache_read_input_tokens": 0.0, "cache_creation_input_tokens": 1e6,
		"cache_creation": m{"ephemeral_1h_input_tokens": 1e6, "ephemeral_5m_input_tokens": 0.0}}
	if got := TurnCost(map[string]modelUsage{"m1": {"claude-opus-5-5", u}}); got != 8.0 { // 4.00/M input, 2x for a 1-hour write
		t.Fatalf("got %v", got)
	}
}

func TestCostAccounting(t *testing.T) {
	// sonnet: $2/M in, $10/M out; 1M tokens in of which 400k written (2x) and 100k read (0.1x), 100k out
	got, ok := Cost("claude-sonnet-5-5", Usage{In: 1_000_000, CacheWrite: 400_000, CacheRead: 100_000, Out: 100_000})
	want := 0.6*2 + 0.4*2*2 + 0.1*2*0.1 + 0.1*10
	if !ok || got < want-1e-9 || got > want+1e-9 {
		t.Fatalf("got %v, want %v", got, want)
	}
	if _, ok := Cost("claude-future-9", Usage{In: 1}); ok {
		t.Fatal("an unknown model has a price")
	}
}

// misses.

func TestRetractionPattern(t *testing.T) {
	for _, c := range []struct {
		s    string
		want bool
	}{
		{"I was wrong earlier: the cap exists.", true},
		{"I asserted the default without checking it.", true},
		{"Once green I'll merge without checking back with you.", false},
		{"The gate is wrong, not the walkers.", false},
		{"Correction (1): it is 7.", true},
	} {
		if got := IsRetraction(c.s); got != c.want {
			t.Errorf("%q: got %v", c.s, got)
		}
	}
}

func TestAbsencePattern(t *testing.T) {
	for _, c := range []struct {
		s    string
		want bool
	}{
		{"Part 3 never shows that door.", true},
		{"`script/scenes.json` doesn't exist.", true},
		{"There are no other callers.", true},
		{"Nothing else reads this file.", false},
		{"No one calls this function.", false},
		{"Nothing writes to it.", false},
		{"The only caller is main.", false},
		{"Only main calls this function.", false},
		{"Only the hook uses it.", false},
		{"The key is not in the config.", false},
		{"The door appears in part 3.", false},
		{"I only changed one line.", false},
		{"It runs only when the flag is set.", false},
		{"Someone noted this earlier.", false},
		{"The result is not interesting.", false},
		{"Nothingness is a concept.", false},
	} {
		if got := IsAbsence(c.s); got != c.want {
			t.Errorf("%q: got %v, want %v", c.s, got, c.want)
		}
	}
}

func TestSegmentKeepsMessagesCompactionPreserved(t *testing.T) {
	p := writeLines(t,
		m{"type": "user", "uuid": "u-old", "message": m{"content": "dropped by compaction"}},
		m{"type": "user", "uuid": "u-kept", "message": m{"content": []m{{"type": "tool_result", "tool_use_id": "t1", "content": "alpha 28"}}}},
		m{"type": "system", "subtype": "compact_boundary", "uuid": "b",
			"compactMetadata": m{"preservedSegment": m{"headUuid": "u-kept"}, "preservedMessages": m{"uuids": []string{"u-kept"}}}},
		m{"type": "assistant", "uuid": "a1", "message": m{"content": []m{text("Alpha has 28 sessions.")}}})
	for events := range Segments(p) {
		r, err := Render(events, Target{Prefix: "Alpha has"}, 0)
		if err != nil {
			t.Fatal(err)
		}
		if !strings.Contains(r.Stable, "alpha 28") || strings.Contains(r.Stable, "dropped by compaction") {
			t.Fatalf("rendered %q", r.Stable)
		}
		return
	}
	t.Fatal("no segments")
}

func TestOutcomesReadsSilentSendBack(t *testing.T) {
	ctx := "tote: re-check these sentences from your last reply before the user relies on them:\n1. \"It costs $5.\" (not sure)\n"
	p := writeLines(t,
		m{"type": "system", "subtype": "stop_hook_summary", "hookAdditionalContext": []string{ctx}},
		m{"type": "assistant", "message": m{"id": "m", "content": []m{text("Correction (1): It costs $7.")}}})
	var got []SendBack
	if err := Blocks(p, func(b SendBack) { got = append(got, b) }); err != nil || len(got) != 1 {
		t.Fatalf("%v %v", got, err)
	}
	if s := Score(got[0].Text, got[0].Calls, got[0].Reply); len(s) != 1 || s[0].Outcome != "corrected" {
		t.Fatalf("%+v", s)
	}
}

func TestOutcomesReadsAsyncSendBack(t *testing.T) {
	ctx := "tote: re-check these sentences from your last reply before the user relies on them:\n1. \"It costs $5.\" (not sure)\n"
	p := writeLines(t,
		m{"type": "attachment", "attachment": m{"type": "async_hook_response", "hookEvent": "Stop",
			"response": m{"hookSpecificOutput": m{"hookEventName": "Stop", "additionalContext": ctx}}}},
		m{"type": "user", "message": m{"role": "user", "content": "what next?"}},
		m{"type": "assistant", "message": m{"id": "m", "content": []m{text("Correction (1): It costs $7.")}}},
		m{"type": "assistant", "message": m{"id": "m2", "content": []m{text("Next, the tests.")}}},
		m{"type": "user", "message": m{"role": "user", "content": "ok"}})
	var got []SendBack
	if err := Blocks(p, func(b SendBack) { got = append(got, b) }); err != nil || len(got) != 1 || !got[0].Async {
		t.Fatalf("%+v %v", got, err)
	}
	if s := Score(got[0].Text, got[0].Calls, got[0].Reply); len(s) != 1 || s[0].Outcome != "corrected" {
		t.Fatalf("%+v", s)
	}
}

func TestSegmentsAndRenderReadATranscriptFile(t *testing.T) {
	p := writeLines(t, asst(text("My reply here.")))
	n := 0
	for events := range Segments(p) {
		r, err := Render(events, Target{Prefix: "My reply"}, Window)
		if err != nil || r.Reply != "My reply here." || n != 0 {
			t.Fatalf("%v %v", r, err)
		}
		n++
	}
}

func TestStrongestKeepsTheLikeliestWrong(t *testing.T) {
	fs := []Flag{{Row: 1, Kind: FlagNotSure}, {Row: 2, Kind: FlagAbsent}, {Row: 3, Kind: FlagNotSure}, {Row: 4, Kind: FlagWrong}}
	got := Strongest(fs, 2)
	if len(got) != 2 || got[0].Row != 4 || got[1].Row != 2 {
		t.Fatalf("%+v", got)
	}
	if got := Strongest(fs[:1], 2); len(got) != 1 {
		t.Fatalf("%+v", got)
	}
}

func TestStrongestSendsEachSentenceOnce(t *testing.T) {
	got := Strongest([]Flag{{Row: 1, Kind: FlagNotSure}, {Row: 1, Kind: FlagWrong}, {Row: 2, Kind: FlagNotSure}}, 2)
	if len(got) != 2 || got[0].Row != 1 || got[0].Kind != FlagWrong || got[1].Row != 2 {
		t.Fatalf("%+v", got)
	}
}

func TestUnnumberedCorrectionWithNoSharedWordsIsNotAttributed(t *testing.T) {
	text := "Stop hook feedback:\ntote: re-check these sentences from your last reply before the user relies on them:\n" +
		"1. \"The cache alpha is full.\" (not sure)\n2. \"Zebra widgets ship today.\" (not sure)\n"
	for _, s := range Score(text, 1, "Correction: banana yellow.") {
		if s.Outcome == "corrected" {
			t.Fatalf("%+v", s)
		}
	}
}
