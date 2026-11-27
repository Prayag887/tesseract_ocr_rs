mod birth_certificate;
mod error;
mod extraction;
mod fields;
#[cfg(test)]
mod golden_tests;
mod ocr;
mod ort_config;
mod preprocess;
mod routes;
mod scanner;
mod visa;
mod visa_qr;

use std::sync::Arc;

use axum::Router;
use axum::extract::DefaultBodyLimit;
use axum::routing::{get, post};
use tower_http::cors::CorsLayer;
use tower_http::services::ServeDir;
use tower_http::trace::TraceLayer;

use routes::AppState;

const MAX_UPLOAD_BYTES: usize = 25 * 1024 * 1024; // 25 MB
/// NID uses 3000, passport 3003.
const DEFAULT_PORT: u16 = 3004;

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt::init();

    // Before any session is built (no-op afterwards).
    ort_config::init_runtime().expect("failed to configure ONNX Runtime");

    let output_dir = std::path::PathBuf::from("scanned_document");
    std::fs::create_dir_all(&output_dir).expect("failed to create scanned_document directory");

    let detector = scanner::DocDetector::load().expect("failed to load document detection model");
    let engine =
        Arc::new(ocr::OcrEngine::load(output_dir.clone()).expect("failed to load OCR models"));
    let extractor = extraction::Extractor::new(engine.clone());
    let birth_reader = birth_certificate::BirthCertificateReader::new(engine.clone());
    let visa_reader = visa::VisaReader::new(engine);
    let max_concurrency = std::env::var("OCR_MAX_CONCURRENCY")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(2)
        .clamp(1, 64);
    tracing::info!(max_concurrency, "image-processing concurrency configured");

    let state = Arc::new(AppState::new(
        detector,
        extractor,
        birth_reader,
        visa_reader,
        tokio::sync::Semaphore::new(max_concurrency),
    ));

    let app = Router::new()
        .route("/health", get(routes::health))
        .route("/scan", post(routes::scan))
        .route("/crop/{id}", post(routes::crop))
        .route("/extract/{id}", post(routes::extract))
        .route("/visa/scan", post(routes::scan))
        .route("/visa/crop/{id}", post(routes::crop))
        .route("/visa/extract/{id}", post(routes::extract_visa))
        .route("/combine", post(routes::combine))
        // Dedicated birth-certificate API (gateway: /birthcertificate/{scan,crop,extract}).
        // scan/crop share the citizenship handlers: same detector and session store.
        .route("/birth-certificate/scan", post(routes::scan))
        .route("/birth-certificate/crop/{id}", post(routes::crop))
        .route(
            "/birth-certificate/extract/{id}",
            post(routes::extract_birth_certificate),
        )
        .nest_service("/scanned_document", ServeDir::new(&output_dir))
        .fallback_service(ServeDir::new("static"))
        .layer(DefaultBodyLimit::max(MAX_UPLOAD_BYTES))
        .layer(TraceLayer::new_for_http())
        // Only reached through the gateway; tighten before exposing directly.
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
