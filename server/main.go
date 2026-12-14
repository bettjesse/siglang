package main

import (
	"crypto/subtle"
	"encoding/json"
	"log"
	"net/http"
	"os"
	"path/filepath"
)

const maxAudioBytes = 25 << 20 // Azure/OpenAI transcription upload limit

type Server struct {
	cfg         Config
	transcriber Transcriber
	translator  Translator
}

func (s *Server) routes() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /api/health", s.handleHealth)
	mux.HandleFunc("POST /api/transcribe", s.handleTranscribe)
	mux.HandleFunc("POST /api/translate", s.handleTranslate)
	if st, err := os.Stat(s.cfg.StaticDir); err == nil && st.IsDir() {
		mux.Handle("/", http.FileServer(http.Dir(s.cfg.StaticDir)))
	}
	if s.cfg.SitePassword != "" {
		return requirePassword(mux, s.cfg.SitePassword)
	}
	return mux
}

// requirePassword asks for HTTP basic auth (any username) on everything except the health check,
// which hosting platforms probe without credentials.
func requirePassword(next http.Handler, password string) http.Handler {
	want := []byte(password)
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, got, _ := r.BasicAuth()
		if r.URL.Path != "/api/health" && subtle.ConstantTimeCompare([]byte(got), want) != 1 {
			w.Header().Set("WWW-Authenticate", `Basic realm="SigLang", charset="UTF-8"`)
			http.Error(w, "password required", http.StatusUnauthorized)
			return
		}
		next.ServeHTTP(w, r)
	})
}

func (s *Server) handleHealth(w http.ResponseWriter, _ *http.Request) {
	_, llm := s.translator.(*RemoteTranslator)
	writeJSON(w, http.StatusOK, map[string]any{"transcription": s.transcriber != nil, "llm": llm})
}

func (s *Server) handleTranscribe(w http.ResponseWriter, r *http.Request) {
	if s.transcriber == nil {
		writeError(w, http.StatusServiceUnavailable, "transcription not configured: set AZURE_OPENAI_* in server/.env")
		return
	}
	r.Body = http.MaxBytesReader(w, r.Body, maxAudioBytes+1<<20)
	file, hdr, err := r.FormFile("audio")
	if err != nil {
		writeError(w, http.StatusBadRequest, "missing 'audio' file: "+err.Error())
		return
	}
	defer file.Close()

	text, err := s.transcriber.Transcribe(r.Context(), filepath.Base(hdr.Filename), file)
	if err != nil {
		log.Printf("transcribe: %v", err)
		writeError(w, http.StatusBadGateway, err.Error())
		return
	}
	signs, err := translateSigns(r.Context(), s.translator, text)
	if err != nil {
		log.Printf("translate: %v", err)
	}
	writeJSON(w, http.StatusOK, map[string]any{"text": text, "gloss": glossOf(signs), "signs": signs})
}

func (s *Server) handleTranslate(w http.ResponseWriter, r *http.Request) {
	var req struct {
		Text string `json:"text"`
	}
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 64<<10)).Decode(&req); err != nil {
		writeError(w, http.StatusBadRequest, "invalid JSON body")
		return
	}
	signs, err := translateSigns(r.Context(), s.translator, req.Text)
	if err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"text": req.Text, "gloss": glossOf(signs), "signs": signs})
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

func writeError(w http.ResponseWriter, status int, msg string) {
	writeJSON(w, status, map[string]string{"error": msg})
}

func main() {
	cfg := loadConfig()
	s := &Server{cfg: cfg, translator: RuleTranslator{}}
	if cfg.TranslatorURL != "" {
		s.translator = NewRemoteTranslator(cfg.TranslatorURL, RuleTranslator{})
		log.Printf("translation: Python service at %s (rule fallback)", cfg.TranslatorURL)
	} else {
		log.Println("translation: word rules (set TRANSLATOR_URL, e.g. http://127.0.0.1:8000, to use the Python translator)")
	}
	if cfg.TranscriptionConfigured() {
		s.transcriber = NewAzureWhisper(cfg)
		log.Printf("transcription: Azure OpenAI %q", cfg.TranscribeDeploy)
	} else {
		log.Println("transcription: off (set AZURE_OPENAI_TRANSCRIBE_DEPLOYMENT); browser speech recognition is used instead")
	}
	log.Printf("listening on %s", cfg.Addr)
	log.Fatal(http.ListenAndServe(cfg.Addr, s.routes()))
}
