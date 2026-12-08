"""
Desktop Application Launcher
Runs in two offline modes:
1. Native Desktop Window Mode (via pywebview)
2. Local Desktop Browser Mode (fallback)

Requirements (Section 5):
- Offline desktop analytical dashboard
- Fully functional without an internet connection during presentation/viva
- Direct access to local datasets, analytics, and 4 trained models
"""

import os
import sys
import time
import threading
import webbrowser

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from src.server import app

PORT = 5000
URL = f"http://127.0.0.1:{PORT}"

def start_server():
    app.run(host="127.0.0.1", port=PORT, debug=False, use_reloader=False)

def main():
    print("=" * 70)
    print("   OMNILINGUA MULTILINGUAL SENTIMENT ANALYTICS DESKTOP APP")
    print("   Text Mining Semester Project - Offline Desktop Application")
    print("=" * 70)
    print(f"[*] Initializing local backend server on {URL}...")
    
    server_thread = threading.Thread(target=start_server, daemon=True)
    server_thread.start()
    time.sleep(1.2)
    
    try:
        import webview
        print("[*] Launching native offline desktop application window...")
        webview.create_window(
            title="OmniLingua - Multilingual Sentiment Analytics Dashboard",
            url=URL,
            width=1380,
            height=900,
            min_size=(1024, 720),
            background_color='#0b0f19'
        )
        webview.start()
    except Exception as e:
        print(f"[!] Native pywebview window initialized fallback ({e}). Opening local offline browser view...")
        webbrowser.open(URL)
        print(f"[*] Offline Dashboard accessible at: {URL}")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\nShutting down OmniLingua Application.")

if __name__ == "__main__":
    main()
