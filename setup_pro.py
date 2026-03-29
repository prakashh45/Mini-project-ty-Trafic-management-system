"""
Traffic Vision Pro - Quick Setup & Configuration Guide
Production-grade traffic management system
"""

import os
import sys

def check_environment():
    """Verify Python and system requirements"""
    print("=" * 80)
    print("TRAFFIC VISION PRO - ENVIRONMENT CHECK")
    print("=" * 80)
    
    # Python version
    print(f"\n✓ Python Version: {sys.version}")
    
    if sys.version_info < (3, 8):
        print("❌ ERROR: Python 3.8+ required!")
        return False
    
    # Check virtual environment
    if hasattr(sys, 'real_prefix') or (hasattr(sys, 'base_prefix') and sys.base_prefix != sys.prefix):
        print("✓ Virtual environment detected")
    else:
        print("⚠️  WARNING: Not running in virtual environment")
    
    # Directory structure
    print("\n" + "=" * 80)
    print("CHECKING DIRECTORY STRUCTURE")
    print("=" * 80)
    
    required_dirs = ['data', 'videos', 'output', 'models']
    
    for dir_name in required_dirs:
        if not os.path.exists(dir_name):
            os.makedirs(dir_name, exist_ok=True)
            print(f"✓ Created directory: {dir_name}/")
        else:
            print(f"✓ Directory exists: {dir_name}/")
    
    return True

def install_dependencies():
    """Install required packages"""
    print("\n" + "=" * 80)
    print("INSTALLING DEPENDENCIES")
    print("=" * 80)
    
    import subprocess
    
    try:
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", 
            "-r", "requirements_pro.txt"
        ])
        print("\n✓ Dependencies installed successfully!")
        return True
    except Exception as e:
        print(f"\n❌ Error installing dependencies: {e}")
        return False

def verify_modules():
    """Verify all required modules are installed"""
    print("\n" + "=" * 80)
    print("VERIFYING MODULES")
    print("=" * 80)
    
    modules = [
        'torch',
        'torchvision',
        'ultralytics',
        'cv2',
        'streamlit',
        'streamlit_folium',
        'plotly',
        'pandas',
        'numpy',
        'folium',
        'openai'
    ]
    
    missing = []
    
    for module in modules:
        try:
            __import__(module)
            print(f"✓ {module}")
        except ImportError:
            print(f"❌ {module} - NOT INSTALLED")
            missing.append(module)
    
    return len(missing) == 0

def create_env_template():
    """Create .env template for API keys"""
    
    env_file = '.env.template'
    
    if not os.path.exists(env_file):
        with open(env_file, 'w') as f:
            f.write("""# Traffic Vision Pro - Environment Configuration

# OpenAI API Key for AI Traffic Assistant
OPENAI_API_KEY=sk-your-api-key-here

# Confidence threshold for vehicle detection (0.0-1.0)
CONFIDENCE_THRESHOLD=0.45

# Max frames to process per direction
MAX_FRAMES_PER_DIRECTION=500

# Enable debug mode
DEBUG=False

# Traffic intersection coordinates (for map display)
INTERSECTION_LAT=28.6139
INTERSECTION_LON=77.2090

# Alert settings
ENABLE_ACCIDENT_ALERTS=True
ENABLE_CONGESTION_ALERTS=True
""")
        print(f"✓ Created {env_file}")
    else:
        print(f"✓ {env_file} already exists")

def main():
    """Run setup"""
    
    print("\n")
    print("╔" + "=" * 78 + "╗")
    print("║" + " " * 78 + "║")
    print("║" + "🚦 TRAFFIC VISION PRO - PRODUCTION SETUP 🚦".center(78) + "║")
    print("║" + " " * 78 + "║")
    print("╚" + "=" * 78 + "╝")
    print()
    
    # Step 1: Check environment
    if not check_environment():
        sys.exit(1)
    
    # Step 2: Create env template
    print("\n" + "=" * 80)
    print("CONFIGURATION")
    print("=" * 80)
    create_env_template()
    
    # Step 3: Ask about installation
    print("\n" + "=" * 80)
    response = input("\nInstall dependencies now? (y/n): ").lower().strip()
    
    if response == 'y':
        if not install_dependencies():
            sys.exit(1)
        
        # Verify installation
        if not verify_modules():
            print("\n⚠️  Some modules failed to install")
            sys.exit(1)
    
    # Final summary
    print("\n" + "=" * 80)
    print("✓ SETUP COMPLETE")
    print("=" * 80)
    
    print("""
📚 QUICK START:

1. Place video files in 'videos/' folder:
   - videos/north.mp4
   - videos/south.mp4
   - videos/east.mp4
   - videos/west.mp4

2. Add OpenAI API key to sidebar when running app

3. Run the dashboard:
   streamlit run app_pro.py

4. Alternative: Direct Python analysis:
   python intersection_new.py --frames 500

📁 Output files will be saved to 'output/' folder:
   - north_analyzed.mp4
   - south_analyzed.mp4
   - east_analyzed.mp4
   - west_analyzed.mp4
   - full_intersection.mp4

🔧 Configuration:
   Edit .env file with your settings

🎯 Features:
   ✓ 4-way intersection analysis
   ✓ Real-time vehicle detection
   ✓ Accident detection & alerts
   ✓ Traffic analytics dashboard
   ✓ AI Traffic Assistant (ChatGPT)
   ✓ Heat maps & visualizations
   ✓ Smart signal optimization

📧 Need help? Check intersection_new.py for detailed usage.
""")

if __name__ == '__main__':
    main()
