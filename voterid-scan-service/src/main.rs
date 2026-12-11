mod error;
mod fields;
mod local_ocr;
mod ort_config;
mod routes;
mod scanner;
mod translit;

use std::sync::Arc;

use axum::Router;
use axum::extract::DefaultBodyLimit;
use axum::routing::{get, post};
use tower_http::cors::CorsLayer;
use tower_http::services::ServeDir;
use tower_http::trace::TraceLayer;

use routes::AppState;

const MAX_UPLOAD_BYTES: usize = 25 * 1024 * 1024; // 25 MB
/// Distinct from the NID (3000), passport (3003) and citizenship (3004)
/// services so all four can run side by side on one host during local dev.
const DEFAULT_PORT: u16 = 3006;

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt::init();

    // Before any session is built — `ort` installs a default environment
    // lazily on first use, and this is a no-op afterwards.
    ort_config::init_runtime().expect("failed to configure ONNX Runtime");

    let output_dir = std::path::PathBuf::from("scanned_document");
    std::fs::create_dir_all(&output_dir).expect("failed to create scanned_document directory");

    let detector = scanner::DocDetector::load().expect("failed to load document detection model");
    let ocr = local_ocr::VoterIdOcrEngine::load().expect("failed to load OCR models");
    let max_concurrency = std::env::var("OCR_MAX_CONCURRENCY")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(2)
        .clamp(1, 64);
    tracing::info!(max_concurrency, "image-processing concurrency configured");

    let state = Arc::new(AppState {
        output_dir: output_dir.clone(),
        detector,
        ocr,
        processing_permits: tokio::sync::Semaphore::new(max_concurrency),
    });

    let app = Router::new()
        .route("/health", get(routes::health))
        // Namespaced like the gateway path (/voterid/...), so the same URL
        // works behind the gateway and when hitting this port directly.
        .route("/voterid/scan", post(routes::scan))
        .route("/voterid/crop/{id}", post(routes::crop))
        .route("/voterid/extract/{id}", post(routes::extract))
        .nest_service("/scanned_document", ServeDir::new(&output_dir))
        .fallback_service(ServeDir::new("static"))
        .layer(DefaultBodyLimit::max(MAX_UPLOAD_BYTES))
        .layer(TraceLayer::new_for_http())
        // See the NID service's src/main.rs (repo root) for why this is permissive.
        .layer(CorsLayer::permissive())
        .with_state(state);

    let port: u16 = std::env::var("PORT")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(DEFAULT_PORT);
    let listener = tokio::net::TcpListener::bind(("0.0.0.0", port))
        .await
        .expect("failed to bind");
    tracing::info!("listening on {}", listener.local_addr().unwrap());

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .expect("server error");
}

async fn shutdown_signal() {
    let ctrl_c = async {
        tokio::signal::ctrl_c()
            .await
            .expect("failed to install Ctrl+C handler");
    };

    #[cfg(unix)]
    let terminate = async {
        tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
            .expect("failed to install SIGTERM handler")
            .recv()
            .await;
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        () = ctrl_c => {},
        () = terminate => {},
    }
    tracing::info!("shutdown signal received");
}
