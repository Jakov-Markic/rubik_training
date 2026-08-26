# checker.py
import torch
from torch.utils.mobile_optimizer import optimize_for_mobile
import os
import glob
import shutil

def find_model_file():
    """Find the best.torchscript file"""
    search_patterns = [
        'runs/**/weights/best.torchscript',
        'runs/**/*.torchscript',
        '**/weights/best.torchscript',
        '**/*.torchscript',
    ]
    
    for pattern in search_patterns:
        matches = glob.glob(pattern, recursive=True)
        if matches:
            # Prefer files named 'best.torchscript' over others
            best_files = [f for f in matches if 'best' in os.path.basename(f)]
            if best_files:
                model_path = best_files[0]
            else:
                model_path = matches[0]
            print(f"✅ Found model: {model_path}")
            return model_path
    
    return None

def convert_model():
    print("=" * 60)
    print("🔄 Rubik's Cube Model Converter")
    print("=" * 60)
    
    # Find the model
    model_path = find_model_file()
    
    if model_path is None:
        print("\n❌ Could not find model file!")
        print("\n📂 Current directory contents:")
        for item in os.listdir('.'):
            if os.path.isdir(item):
                print(f"  📁 {item}/")
            else:
                print(f"  📄 {item}")
        
        print("\n🔍 Searching in runs folder...")
        if os.path.exists('runs'):
            for root, dirs, files in os.walk('runs'):
                print(f"  📁 {root}/")
                for file in files:
                    if file.endswith(('.torchscript', '.pt')):
                        print(f"    ⭐ {file}")
        return False
    
    try:
        print(f"\n📁 Loading model: {model_path}")
        model = torch.jit.load(model_path, map_location='cpu')
        model.eval()
        print("✅ Model loaded successfully!")
        
        # Try to determine input size
        test_sizes = [224, 416, 640]
        input_shape = None
        
        for size in test_sizes:
            try:
                dummy = torch.randn(1, 3, size, size)
                _ = model(dummy)
                input_shape = (1, 3, size, size)
                print(f"✅ Model accepts input shape: {input_shape}")
                break
            except:
                continue
        
        if input_shape is None:
            print("⚠️  Could not determine input shape, using default")
            input_shape = (1, 3, 224, 224)
        
        print("\n🔄 Optimizing for mobile...")
        optimized_model = optimize_for_mobile(model)
        
        # Save to output
        output_path = 'best.ptl'
        print(f"💾 Saving to: {output_path}")
        optimized_model._save_for_lite_interpreter(output_path)
        
        if os.path.exists(output_path):
            size = os.path.getsize(output_path) / (1024 * 1024)
            print(f"✅ Model converted successfully!")
            print(f"   File size: {size:.2f} MB")
            print(f"   Location: {os.path.abspath(output_path)}")
            
            # Create assets folder
            os.makedirs('assets/models', exist_ok=True)
            shutil.copy2(output_path, 'assets/models/best.ptl')
            print(f"✅ Copied to: assets/models/best.ptl")
            
            print("\n" + "=" * 60)
            print("✅ SUCCESS! Model ready for Flutter")
            print("=" * 60)
            print(f"\n📁 Model at: {os.path.abspath('assets/models/best.ptl')}")
            print(f"📐 Expected input shape: {input_shape}")
            
            return True
        else:
            print("❌ Output file not created!")
            return False
            
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    convert_model()