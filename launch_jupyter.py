#!/usr/bin/env python3
"""
Quick launcher script for the emotion detection Jupyter notebook.
Automatically opens the notebook in your default browser.
"""

import subprocess
import sys
import os
from pathlib import Path

def check_jupyter_installed():
    """Check if Jupyter is installed."""
    try:
        subprocess.run(["jupyter", "--version"], 
                      capture_output=True, check=True)
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False

def install_requirements():
    """Install requirements if needed."""
    print("🔄 Installing required packages...")
    try:
        subprocess.run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"], 
                      check=True)
        print("✅ Requirements installed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Error installing requirements: {e}")
        return False

def launch_jupyter():
    """Launch Jupyter notebook."""
    notebook_path = Path("emotion_detection.ipynb")
    
    if not notebook_path.exists():
        print("❌ Error: emotion_detection.ipynb not found!")
        return False
    
    print("🚀 Launching Jupyter notebook...")
    print("📝 This will open the emotion detection notebook in your browser")
    
    try:
        # Launch Jupyter with the specific notebook
        subprocess.run([
            "jupyter", "notebook", 
            str(notebook_path),
            "--browser"
        ])
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Error launching Jupyter: {e}")
        return False
    except KeyboardInterrupt:
        print("\n👋 Jupyter server stopped by user")
        return True

def main():
    """Main launcher function."""
    print("🎭 Human Face Emotion Detection - Jupyter Launcher")
    print("=" * 50)
    
    # Check if Jupyter is installed
    if not check_jupyter_installed():
        print("⚠️  Jupyter not found. Installing requirements...")
        if not install_requirements():
            print("❌ Failed to install requirements. Please run:")
            print("   pip install -r requirements.txt")
            sys.exit(1)
    
    # Launch the notebook
    success = launch_jupyter()
    
    if success:
        print("\n🎉 Jupyter session completed!")
        print("💡 Tip: Next time you can also run: jupyter notebook emotion_detection.ipynb")
    else:
        print("\n❌ Failed to launch Jupyter notebook")
        print("💡 Try running manually: jupyter notebook emotion_detection.ipynb")
        sys.exit(1)

if __name__ == "__main__":
    main()
