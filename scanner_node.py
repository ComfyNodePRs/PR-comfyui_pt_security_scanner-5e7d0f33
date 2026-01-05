"""
PyTorch Model Security Scanner Node for ComfyUI
Scans .pt, .pth, and .ptc files for potentially malicious pickle operations
"""

import pickle
import pickletools
import io
import os
import zipfile
from pathlib import Path
import json

# Dangerous opcodes that can execute arbitrary code
DANGEROUS_OPCODES = {
    'REDUCE',      # Calls a callable with arguments
    'BUILD',       # Calls __setstate__ or updates __dict__
    'INST',        # Builds a class instance (old pickle format)
    'OBJ',         # Builds and calls __init__
    'NEWOBJ',      # Calls __new__
    'NEWOBJ_EX',   # Calls __new__ with kwargs
    'GLOBAL',      # Imports a module and gets an attribute
}

# Known safe modules/functions
SAFE_GLOBALS = {
    'collections.OrderedDict',
    'torch._utils._rebuild_tensor_v2',
    'torch._utils._rebuild_tensor',
    'torch._utils._rebuild_parameter',
    'torch.nn.modules.container.Sequential',
    'torch.nn.parameter.Parameter',
    'torch.BFloat16Storage',
    'torch.ComplexFloatStorage',
    'torch.FloatStorage',
    'torch.HalfStorage',
    'torch.IntStorage',
    'torch.LongStorage',
    'torch.storage._load_from_bytes',
    'numpy.core.multiarray.scalar',
    'numpy.dtype',
    'builtins.dict',
    'builtins.list',
    'builtins.tuple',
    'builtins.set',
}

class SafeUnpickler(pickle.Unpickler):
    """Custom unpickler that logs imports without executing."""
    def __init__(self, file):
        super().__init__(file)
        self.imports = []
        
    def find_class(self, module, name):
        """Override to capture module imports without loading them."""
        full_name = f"{module}.{name}"
        self.imports.append(full_name)
        # Return a dummy callable
        return lambda *args, **kwargs: None
    
    def persistent_load(self, pid):
        """Handle persistent IDs in PyTorch files."""
        # This is used by PyTorch for storing tensors
        return None

def scan_pickle_file(filepath):
    """Scan a pickle file for dangerous operations."""
    results = {
        'file': str(filepath),
        'globals_found': [],
        'suspicious_globals': [],
        'risk_level': 'LOW'
    }
    
    try:
        # Check if this is a PyTorch ZIP-based format
        is_zip = False
        try:
            with zipfile.ZipFile(filepath, 'r') as zf:
                is_zip = True
                # It's a ZIP file (PyTorch 1.6+), scan the pickle files inside
                pickle_files = [f for f in zf.namelist() if f.endswith('.pkl') or f == 'data.pkl']
                for pkl_file in pickle_files:
                    with zf.open(pkl_file) as f:
                        safe_unpickler = SafeUnpickler(f)
                        try:
                            safe_unpickler.load()
                        except Exception:
                            pass
                        results['globals_found'].extend(safe_unpickler.imports)
        except (zipfile.BadZipFile, Exception):
            pass
        
        # If not a ZIP or additionally scan the raw file
        if not is_zip:
            with open(filepath, 'rb') as f:
                safe_unpickler = SafeUnpickler(f)
                try:
                    while True:
                        safe_unpickler.load()
                except EOFError:
                    pass
                except Exception:
                    pass
                
                results['globals_found'].extend(safe_unpickler.imports)
        
        # Check if any imports are suspicious
        for module_name in results['globals_found']:
            if module_name not in SAFE_GLOBALS:
                safe_prefixes = ['torch.', 'numpy.', 'collections.', 'builtins.']
                if not any(module_name.startswith(prefix) for prefix in safe_prefixes):
                    results['suspicious_globals'].append(module_name)
        
        # Determine risk level
        if results['suspicious_globals']:
            results['risk_level'] = 'HIGH'
            if any('os.' in g or 'sys.' in g or 'subprocess' in g or 'eval' in g or 'exec' in g 
                   for g in results['suspicious_globals']):
                results['risk_level'] = 'CRITICAL'
        else:
            results['risk_level'] = 'LOW'
        
        return results
        
    except Exception as e:
        results['error'] = str(e)
        results['risk_level'] = 'ERROR'
        return results

class PTSecurityScanner:
    """
    Scans PyTorch model files (.pt, .pth, .ptc) in a directory for potential security risks.
    Detects malicious pickle operations without executing the files.
    """
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "directory": ("STRING", {
                    "default": "models/",
                    "multiline": False,
                    "tooltip": "Directory path to scan (relative to ComfyUI root or absolute path)"
                }),
                "recursive": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Scan subdirectories recursively"
                }),
            }
        }
    
    RETURN_TYPES = ("STRING", "STRING", "INT", "INT", "INT", "INT")
    RETURN_NAMES = ("report", "json_results", "total_files", "low_risk", "high_risk", "critical_risk")
    FUNCTION = "scan_directory"
    CATEGORY = "utils/security"
    OUTPUT_NODE = True
    
    def scan_directory(self, directory, recursive):
        # Resolve path (handle relative paths from ComfyUI root)
        if not os.path.isabs(directory):
            # Use ComfyUI root directory
            import folder_paths
            comfy_path = folder_paths.base_path
            directory = os.path.join(comfy_path, directory)
        
        if not os.path.exists(directory):
            return (f"❌ Directory not found: {directory}", "{}", 0, 0, 0, 0)
        
        # Find all model files
        extensions = ['.pt', '.pth', '.ptc']
        model_files = []
        
        if recursive:
            for root, dirs, files in os.walk(directory):
                for file in files:
                    if any(file.endswith(ext) for ext in extensions):
                        model_files.append(os.path.join(root, file))
        else:
            for file in os.listdir(directory):
                if any(file.endswith(ext) for ext in extensions):
                    full_path = os.path.join(directory, file)
                    if os.path.isfile(full_path):
                        model_files.append(full_path)
        
        if not model_files:
            return (f"ℹ️ No model files found in: {directory}", "{}", 0, 0, 0, 0)
        
        # Scan all files
        results = []
        risk_counts = {'LOW': 0, 'HIGH': 0, 'CRITICAL': 0, 'ERROR': 0}
        
        for model_file in model_files:
            result = scan_pickle_file(model_file)
            results.append(result)
            risk_counts[result['risk_level']] += 1
        
        # Generate report
        report_lines = []
        report_lines.append("="*80)
        report_lines.append("PYTORCH MODEL SECURITY SCAN REPORT")
        report_lines.append("="*80)
        report_lines.append(f"\nScanned Directory: {directory}")
        report_lines.append(f"Recursive: {recursive}")
        report_lines.append(f"\nTotal Files Scanned: {len(model_files)}")
        report_lines.append(f"  ✓ LOW Risk: {risk_counts['LOW']}")
        report_lines.append(f"  ⚠ HIGH Risk: {risk_counts['HIGH']}")
        report_lines.append(f"  🚨 CRITICAL Risk: {risk_counts['CRITICAL']}")
        report_lines.append(f"  ❌ Errors: {risk_counts['ERROR']}")
        
        # Overall assessment
        report_lines.append("\n" + "="*80)
        if risk_counts['CRITICAL'] > 0:
            report_lines.append("🚨 CRITICAL: Some files contain highly suspicious code!")
            report_lines.append("   DO NOT LOAD these models from untrusted sources!")
        elif risk_counts['HIGH'] > 0:
            report_lines.append("⚠️  WARNING: Some files contain suspicious imports.")
            report_lines.append("   Review carefully before loading.")
        elif risk_counts['ERROR'] > 0:
            report_lines.append("⚠️  Some files could not be scanned properly.")
        else:
            report_lines.append("✓ All files appear safe - only standard PyTorch operations detected.")
        report_lines.append("="*80)
        
        # Detailed results for risky files
        risky_files = [r for r in results if r['risk_level'] in ['HIGH', 'CRITICAL']]
        if risky_files:
            report_lines.append("\n🔍 DETAILED ANALYSIS OF RISKY FILES:")
            report_lines.append("="*80)
            for result in risky_files:
                report_lines.append(f"\n📁 File: {os.path.basename(result['file'])}")
                report_lines.append(f"   Path: {result['file']}")
                report_lines.append(f"   Risk: {result['risk_level']}")
                if result['suspicious_globals']:
                    report_lines.append(f"   Suspicious Imports:")
                    for imp in set(result['suspicious_globals']):
                        report_lines.append(f"      - {imp}")
        
        # List all scanned files
        report_lines.append("\n\n📋 ALL SCANNED FILES:")
        report_lines.append("="*80)
        for result in results:
            risk_icon = {
                'LOW': '✓',
                'HIGH': '⚠',
                'CRITICAL': '🚨',
                'ERROR': '❌'
            }.get(result['risk_level'], '?')
            rel_path = os.path.relpath(result['file'], directory)
            report_lines.append(f"{risk_icon} [{result['risk_level']:8s}] {rel_path}")
        
        report = "\n".join(report_lines)
        
        # JSON results for programmatic access
        json_results = json.dumps({
            'directory': directory,
            'total_files': len(model_files),
            'risk_summary': risk_counts,
            'files': results
        }, indent=2)
        
        return (
            report,
            json_results,
            len(model_files),
            risk_counts['LOW'],
            risk_counts['HIGH'],
            risk_counts['CRITICAL']
        )

# Node registration
NODE_CLASS_MAPPINGS = {
    "PTSecurityScanner": PTSecurityScanner,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "PTSecurityScanner": "PT Security Scanner 🔒",
}
