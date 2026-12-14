package main

import (
	"bufio"
	"os"
	"strings"
)

type Config struct {
	Addr               string
	AzureEndpoint      string
	AzureAPIKey        string
	TranscribeDeploy   string
	AzureAPIVersion    string
	TranscribeLanguage string
	TranslatorURL      string
	StaticDir          string
	// SitePassword, when set, puts the whole site behind HTTP basic auth (for shared staging links).
	SitePassword string
}

func (c Config) TranscriptionConfigured() bool {
	return c.AzureEndpoint != "" && c.AzureAPIKey != "" && c.TranscribeDeploy != ""
}

func loadConfig() Config {
	loadDotEnv(".env")
	return Config{
		Addr:               getenv("ADDR", ":8080"),
		AzureEndpoint:      strings.TrimRight(os.Getenv("AZURE_OPENAI_ENDPOINT"), "/"),
		AzureAPIKey:        os.Getenv("AZURE_OPENAI_API_KEY"),
		TranscribeDeploy:   os.Getenv("AZURE_OPENAI_TRANSCRIBE_DEPLOYMENT"),
		AzureAPIVersion:    getenv("AZURE_OPENAI_API_VERSION", "2024-06-01"),
		TranscribeLanguage: os.Getenv("TRANSCRIBE_LANGUAGE"),
		TranslatorURL:      strings.TrimRight(os.Getenv("TRANSLATOR_URL"), "/"),
		StaticDir:          getenv("STATIC_DIR", "../web/dist"),
		SitePassword:       os.Getenv("SITE_PASSWORD"),
	}
}

func getenv(key, def string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return def
}

// loadDotEnv sets variables from a KEY=VALUE file without overriding the real environment.
func loadDotEnv(path string) {
	f, err := os.Open(path)
	if err != nil {
		return
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		k, v, ok := strings.Cut(line, "=")
		if !ok {
			continue
		}
		k = strings.TrimSpace(k)
		v = strings.Trim(strings.TrimSpace(v), `"'`)
		if _, exists := os.LookupEnv(k); !exists {
			os.Setenv(k, v)
		}
	}
}
