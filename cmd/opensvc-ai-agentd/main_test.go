package main

import (
	"context"
	"crypto/tls"
	"crypto/x509"
	"encoding/pem"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"github.com/opensvc/ai-agent/internal/config"
	"github.com/opensvc/ai-agent/internal/docs"
)

func TestNewHTTPServerHardening(t *testing.T) {
	server := newHTTPServer("127.0.0.1:8090", http.HandlerFunc(func(http.ResponseWriter, *http.Request) {}))
	if server.MaxHeaderBytes != maxHTTPHeaderBytes {
		t.Fatalf("MaxHeaderBytes = %d, want %d", server.MaxHeaderBytes, maxHTTPHeaderBytes)
	}
	if server.ReadHeaderTimeout <= 0 || server.ReadTimeout <= 0 || server.IdleTimeout <= 0 {
		t.Fatalf("server timeouts are not all positive: %+v", server)
	}
}

func TestHTTPSListener(t *testing.T) {
	fixture := httptest.NewTLSServer(nil)
	defer fixture.Close()
	certFile := filepath.Join(t.TempDir(), "agent.crt")
	keyFile := filepath.Join(t.TempDir(), "agent.key")
	cert := fixture.TLS.Certificates[0]
	key, err := x509.MarshalPKCS8PrivateKey(cert.PrivateKey)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(certFile, pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: cert.Certificate[0]}), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(keyFile, pem.EncodeToMemory(&pem.Block{Type: "PRIVATE KEY", Bytes: key}), 0600); err != nil {
		t.Fatal(err)
	}
	listener, tlsConfig, err := listenHTTPS(config.Config{ListenAddress: "127.0.0.1:0", TLSCertFile: certFile, TLSKeyFile: keyFile})
	if err != nil {
		t.Fatal(err)
	}
	if tlsConfig.MinVersion < tls.VersionTLS12 {
		t.Fatal("TLS minimum version not enforced")
	}
	server := newHTTPServer(listener.Addr().String(), http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.TLS == nil {
			t.Error("request reached handler without TLS")
		}
		_, _ = io.WriteString(w, "healthy")
	}))
	server.TLSConfig = tlsConfig
	done := make(chan error, 1)
	go func() { done <- server.ServeTLS(listener, "", "") }()
	t.Cleanup(func() { _ = server.Close(); <-done })
	response, err := fixture.Client().Get("https://" + listener.Addr().String() + "/health")
	if err != nil {
		t.Fatal(err)
	}
	body, err := io.ReadAll(response.Body)
	response.Body.Close()
	if err != nil || string(body) != "healthy" {
		t.Fatalf("HTTPS response=%q err=%v", body, err)
	}
	if response, err := http.Get("https://" + listener.Addr().String() + "/health"); err == nil {
		response.Body.Close()
		t.Fatal("untrusted TLS certificate accepted")
	}
	response, err = http.Get("http://" + listener.Addr().String() + "/health")
	if err == nil {
		defer response.Body.Close()
		if response.StatusCode != http.StatusBadRequest {
			t.Fatalf("plaintext HTTP status=%d", response.StatusCode)
		}
	}
}

func TestHTTPSListenerRejectsInvalidCertificateBeforeBind(t *testing.T) {
	listener, _, err := listenHTTPS(config.Config{ListenAddress: "127.0.0.1:0", TLSCertFile: filepath.Join(t.TempDir(), "missing.crt"), TLSKeyFile: filepath.Join(t.TempDir(), "missing.key")})
	if err == nil || listener != nil {
		t.Fatalf("listener=%v err=%v", listener, err)
	}
}

func TestShutdownHTTPServerDrainsActiveRequest(t *testing.T) {
	started := make(chan struct{})
	release := make(chan struct{})
	server := httptest.NewServer(http.HandlerFunc(func(response http.ResponseWriter, _ *http.Request) {
		close(started)
		<-release
		_, _ = io.WriteString(response, "done")
	}))
	t.Cleanup(server.Close)

	requestDone := make(chan error, 1)
	go func() {
		response, err := server.Client().Get(server.URL)
		if err == nil {
			_, err = io.ReadAll(response.Body)
			_ = response.Body.Close()
		}
		requestDone <- err
	}()
	<-started

	shutdownDone := make(chan error, 1)
	go func() {
		shutdownDone <- shutdownHTTPServer(server.Config, time.Second)
	}()
	select {
	case err := <-shutdownDone:
		t.Fatalf("shutdown returned before active request completed: %v", err)
	case <-time.After(20 * time.Millisecond):
	}
	close(release)

	if err := <-requestDone; err != nil {
		t.Fatalf("active request failed during graceful shutdown: %v", err)
	}
	if err := <-shutdownDone; err != nil {
		t.Fatalf("graceful shutdown: %v", err)
	}
}

func TestShutdownHTTPServerForcesCancellationAfterDeadline(t *testing.T) {
	started := make(chan struct{})
	canceled := make(chan struct{})
	server := httptest.NewServer(http.HandlerFunc(func(_ http.ResponseWriter, request *http.Request) {
		close(started)
		<-request.Context().Done()
		close(canceled)
	}))
	t.Cleanup(server.Close)

	requestDone := make(chan error, 1)
	go func() {
		response, err := server.Client().Get(server.URL)
		if response != nil {
			_ = response.Body.Close()
		}
		requestDone <- err
	}()
	<-started

	err := shutdownHTTPServer(server.Config, 20*time.Millisecond)
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("forced shutdown error = %v, want deadline exceeded", err)
	}
	select {
	case <-canceled:
	case <-time.After(time.Second):
		t.Fatal("active request context was not canceled")
	}
	if err := <-requestDone; err == nil {
		t.Fatal("forced connection close returned no client error")
	}
}

// TestLoadShelvesReadsTheCollectorForOC3Only gives om3 the pages of the
// agent, and oc3, when it is served, the pages of the collector too; with oc3
// not served, its shelf is not made.
func TestLoadShelvesReadsTheCollectorForOC3Only(t *testing.T) {
	pages := map[string]string{
		"/llms.txt": "# OpenSVC\n\nBuild: abc 2026-12-16.\nKeyword reference: OpenSVC agent v3.0.0-rc80.\n\n" +
			"## Agent\n\n- [Freeze](agent/apps.operate.freeze.md): How to freeze a service.\n\n" +
			"## Collector\n\n- [Checks](collector/checks.md): The checks of the collector.\n",
		"/agent/apps.operate.freeze.md": "# Freeze\n\nA frozen service is not orchestrated.\n",
		"/collector/checks.md":          "# Checks\n\nA check without a threshold never raises an alert.\n",
	}
	server := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		page, ok := pages[r.URL.Path]
		if !ok {
			http.NotFound(w, r)
			return
		}
		_, _ = w.Write([]byte(page))
	}))
	defer server.Close()
	collectorFound := func(t *testing.T, shelf interface {
		Latest() *docs.Library
	}) bool {
		t.Helper()
		sections, err := shelf.Latest().Search("check threshold alert", 3)
		if err != nil {
			t.Fatal(err)
		}
		return slices.ContainsFunc(sections, func(section docs.Section) bool { return section.Page == "collector/checks.md" })
	}
	om3Shelf, oc3Shelf := loadShelves(server.URL+"/", server.Client(), true)
	if om3Shelf == nil || oc3Shelf == nil {
		t.Fatalf("shelves om3 %v, oc3 %v", om3Shelf, oc3Shelf)
	}
	if collectorFound(t, om3Shelf) || !collectorFound(t, oc3Shelf) {
		t.Errorf("collector found: om3 %v, oc3 %v", collectorFound(t, om3Shelf), collectorFound(t, oc3Shelf))
	}
	if om3Shelf, oc3Shelf := loadShelves(server.URL+"/", server.Client(), false); om3Shelf == nil || oc3Shelf != nil {
		t.Errorf("oc3 not served: shelves om3 %v, oc3 %v", om3Shelf, oc3Shelf)
	}
}
