//! Measures request decoding and encoding with a large inline image.

use mpx_tower::transport::HttpTranslator as _;
use std::{
    hint::black_box,
    time::{Duration, Instant},
};

use bytes::Bytes;
use http::{Request, header};
use mpx_protocol::{Protocol, Translator};
use serde_json::json;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    const ITERATIONS: u32 = 50;

    let data = "A".repeat(4 << 20);
    let body = Bytes::from(
        json!({
            "model": "m",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "x"},
                    {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{data}")}},
                ],
            }],
        })
        .to_string(),
    );
    let translator = Translator::default();
    for target in [Protocol::ChatCompletions, Protocol::Messages] {
        let mut decode_time = Duration::ZERO;
        let mut encode_time = Duration::ZERO;
        for _ in 0..ITERATIONS {
            let start = Instant::now();
            let request = Request::post("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(body.clone())?;
            let decoded = translator.decode_http_request(request)?;
            decode_time += start.elapsed();

            let start = Instant::now();
            black_box(translator.encode_http_request(&decoded, target)?);
            encode_time += start.elapsed();
        }
        println!(
            "{target}: decode {:?} encode {:?}",
            decode_time / ITERATIONS,
            encode_time / ITERATIONS,
        );
    }
    Ok(())
}
