import { defineConfig } from 'vite';

export default defineConfig({
    // Prebundling relocates ONNX Runtime's module without its adjacent WASM file.
    optimizeDeps: { exclude: ['onnxruntime-web', 'onnxruntime-web/webgpu'] },
    // Cross-origin isolation enables multi-threaded WASM inference in the browser.
    server: {
        headers: {
            'Cross-Origin-Opener-Policy': 'same-origin',
            'Cross-Origin-Embedder-Policy': 'require-corp',
        },
    },
});
