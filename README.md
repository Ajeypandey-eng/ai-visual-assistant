# AI Visual Assistant (Mobile Web Edition)

A powerful AI-powered visual assistant that runs on your PC and streams to your mobile device via a web browser. It uses computer vision to detect objects, read text (OCR), generate image captions, and estimate depth, providing audio feedback to the user.

## Features

-   **Real-time Object Detection**: Identifies objects (people, cars, chairs, etc.) using YOLOv8.
-   **OCR (Optical Character Recognition)**: Reads text from the environment using EasyOCR.
-   **Image Captioning**: Describes the scene using the BLIP model.
-   **Depth Warning**: Alerts if objects are too close using MiDaS.
-   **Mobile Web Interface**: Access the assistant from any device on your local network.
-   **Low Latency**: Optimized video streaming for smooth performance over Wi-Fi.
-   **Glassmorphism UI**: Modern, dark-themed user interface.

## Prerequisites

-   **Python 3.10+**
-   **CUDA-capable GPU** (Recommended for best performance, but runs on CPU).
-   **Webcam** (if running locally) or **Mobile Device** (for the web app).

## Installation

1.  Clone the repository:
    ```bash
    git clone https://github.com/yourusername/ai-visual-assistant.git
    cd ai-visual-assistant
    ```

2.  Create a virtual environment (optional but recommended):
    ```bash
    python -m venv venv
    # Windows
    venv\Scripts\activate
    # Linux/Mac
    source venv/bin/activate
    ```

3.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

## Usage

1.  **Start the Server**:
    Double-click `start_app.bat` OR run:
    ```bash
    python -m uvicorn server:app --host 0.0.0.0 --port 8000
    ```

2.  **Connect from Mobile**:
    -   Find your PC's local IP address (e.g., `192.168.1.x`).
    -   Open Chrome (or another browser) on your Android/iOS device.
    -   Navigate to `http://<YOUR_PC_IP>:8000`.
    -   **Note**: You may need to allow camera access for "Insecure origins" if using HTTP.
        -   Go to `chrome://flags/#unsafely-treat-insecure-origin-as-secure` on your phone.
        -   Add `http://<YOUR_PC_IP>:8000` to the list and enable it.

3.  **Controls**:
    -   **Start Camera**: Begins streaming video to the server.
    -   **OCR**: Toggles text reading.
    -   **Caption**: Toggles scene description.
    -   **Depth**: Toggles proximity warnings.

## Note on Accuracy vs. Speed

This project uses the **YOLOv8 Nano (`yolov8n`)** model by default.
-   **Pros**: Extremely fast, runs well on CPUs and older GPUs, low latency.
-   **Cons**: Less accurate than larger models, might miss small objects or flicker.

If you have a powerful GPU and want higher accuracy, you can modify `server.py` to load `yolov8s.pt` or `yolov8m.pt` instead.

## License

MIT
