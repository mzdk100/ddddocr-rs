use {
    ddddocr::{get_ort_environment_or_init, DdddOcr},
    tokio::fs::read,
};

#[tokio::test]
async fn test_ocr_classification() {
    // Load the ONNX model and charset
    let env = get_ort_environment_or_init().expect("Failed to initialize ORT environment");
    let mut ocr = DdddOcr::new("ddddocr.onnx", env).expect("Failed to load OCR model");

    // Load test image
    let image_data = read("test.png").await.expect("Failed to read test image");

    // Perform classification and get string result
    let result = ocr
        .classification(&image_data)
        .await
        .expect("Classification failed");

    assert_eq!("消息", result);
}
