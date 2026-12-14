package main

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"
)

func TestRuleTranslator(t *testing.T) {
	cases := []struct {
		in   string
		want []string
	}{
		{"Hello, my name is Jesse.", []string{"HELLO", "MY", "NAME", "JESSE"}},
		{"Thank you!", []string{"THANK-YOU"}},
		{"How are you?", []string{"HOW", "YOU"}},
		{"I'm going to school", []string{"ME", "GO", "SCHOOL"}},
		{"I don't want water", []string{"ME", "NOT", "WANT", "WATER"}},
		{"  ", nil},
	}
	for _, c := range cases {
		got, err := RuleTranslator{}.Translate(context.Background(), c.in)
		if err != nil {
			t.Fatal(err)
		}
		if !reflect.DeepEqual(got, c.want) {
			t.Errorf("Translate(%q) = %v, want %v", c.in, got, c.want)
		}
	}
}

func TestAzureWhisperRequest(t *testing.T) {
	var gotPath, gotKey, gotFile, gotName string
	azure := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotPath = r.URL.RequestURI()
		gotKey = r.Header.Get("api-key")
		f, hdr, err := r.FormFile("file")
		if err != nil {
			t.Errorf("form file: %v", err)
			return
		}
		b, _ := io.ReadAll(f)
		gotFile, gotName = string(b), hdr.Filename
		w.Write([]byte(`{"text":"hello world"}`))
	}))
	defer azure.Close()

	a := &AzureWhisper{Endpoint: azure.URL, APIKey: "k", Deployment: "whisper", APIVersion: "2024-06-01", Client: azure.Client()}
	text, err := a.Transcribe(context.Background(), "clip.webm", strings.NewReader("AUDIO"))
	if err != nil {
		t.Fatal(err)
	}
	if text != "hello world" || gotKey != "k" || gotFile != "AUDIO" || gotName != "clip.webm" ||
		gotPath != "/openai/deployments/whisper/audio/transcriptions?api-version=2024-06-01" {
		t.Errorf("unexpected: text=%q key=%q file=%q name=%q path=%q", text, gotKey, gotFile, gotName, gotPath)
	}
}

func TestAzureWhisperError(t *testing.T) {
	azure := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, `{"error":"bad key"}`, http.StatusUnauthorized)
	}))
	defer azure.Close()
	a := &AzureWhisper{Endpoint: azure.URL, Deployment: "d", Client: azure.Client()}
	if _, err := a.Transcribe(context.Background(), "a.webm", strings.NewReader("x")); err == nil || !strings.Contains(err.Error(), "401") {
		t.Errorf("want 401 error, got %v", err)
	}
}

func TestRemoteTranslator(t *testing.T) {
	status := http.StatusOK
	var gotText string
	svc := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/translate" {
			t.Errorf("path %s", r.URL.Path)
		}
		var req struct{ Text string }
		_ = json.NewDecoder(r.Body).Decode(&req)
		gotText = req.Text
		w.WriteHeader(status)
		w.Write([]byte(`{"signs":[{"gloss":"your","nmm":"Brow-Down"},{"gloss":"name","nmm":"wink"},{"gloss":"my-friend","nmm":"brow-up"},{"gloss":"what","nmm":"brow-down"}]}`))
	}))
	defer svc.Close()
	tr := NewRemoteTranslator(svc.URL+"/", RuleTranslator{})
	tr.Client = svc.Client()

	got, err := tr.TranslateSigns(context.Background(), "What is your name?")
	if err != nil {
		t.Fatal(err)
	}
	want := []Sign{{"YOU", NMMBrowDown}, {"NAME", ""}, {"MY", NMMBrowUp}, {"FRIEND", NMMBrowUp}, {"WHAT", NMMBrowDown}}
	if !reflect.DeepEqual(got, want) || gotText != "What is your name?" {
		t.Errorf("signs = %v (text %q), want %v", got, gotText, want)
	}

	status = http.StatusBadGateway
	gloss, _ := tr.Translate(context.Background(), "What is your name?")
	if want := []string{"WHAT", "YOU", "NAME"}; !reflect.DeepEqual(gloss, want) {
		t.Errorf("fallback gloss = %v, want %v", gloss, want)
	}
}

func TestRemoteTranslatorUnreachableFallsBack(t *testing.T) {
	svc := httptest.NewServer(http.NotFoundHandler())
	url := svc.URL
	svc.Close()
	tr := NewRemoteTranslator(url, RuleTranslator{})
	got, _ := tr.Translate(context.Background(), "Thank you")
	if want := []string{"THANK-YOU"}; !reflect.DeepEqual(got, want) {
		t.Errorf("fallback gloss = %v, want %v", got, want)
	}
}

func TestHandleTranslateIncludesSigns(t *testing.T) {
	s := &Server{translator: RuleTranslator{}}
	rec := httptest.NewRecorder()
	s.routes().ServeHTTP(rec, httptest.NewRequest("POST", "/api/translate", strings.NewReader(`{"text":"Thank you"}`)))
	if got, want := strings.TrimSpace(rec.Body.String()), `{"gloss":["THANK-YOU"],"signs":[{"gloss":"THANK-YOU"}],"text":"Thank you"}`; got != want {
		t.Errorf("body = %s, want %s", got, want)
	}
	rec = httptest.NewRecorder()
	s.routes().ServeHTTP(rec, httptest.NewRequest("POST", "/api/translate", strings.NewReader(`{"text":"  "}`)))
	if !strings.Contains(rec.Body.String(), `"gloss":[]`) {
		t.Errorf("empty input should give an empty gloss array, got %s", rec.Body.String())
	}
}

func TestSitePassword(t *testing.T) {
	h := (&Server{cfg: Config{SitePassword: "s3cret"}, translator: RuleTranslator{}}).routes()
	cases := []struct {
		method, path, password string
		want                   int
	}{
		{http.MethodPost, "/api/translate", "", http.StatusUnauthorized},
		{http.MethodPost, "/api/translate", "wrong", http.StatusUnauthorized},
		{http.MethodPost, "/api/translate", "s3cret", http.StatusOK},
		{http.MethodGet, "/api/health", "", http.StatusOK},
	}
	for _, c := range cases {
		req := httptest.NewRequest(c.method, c.path, strings.NewReader(`{"text":"hello"}`))
		if c.password != "" {
			req.SetBasicAuth("anyone", c.password)
		}
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		if rec.Code != c.want {
			t.Errorf("%s %s with password %q: status %d, want %d", c.method, c.path, c.password, rec.Code, c.want)
		}
	}
}
