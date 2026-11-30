"""Standard-library availability check; does not import numerical libraries."""
import importlib.metadata
import importlib.util
import json
import platform
import sys

PACKAGES = {'numpy': 'numpy', 'scipy': 'scipy', 'yaml': 'PyYAML',
            'psutil': 'psutil', 'cv2': 'opencv-python'}


def check(version=None, find_spec=None):
    version = tuple(sys.version_info[:3] if version is None else version)
    find_spec = find_spec or importlib.util.find_spec
    missing = [name for name in PACKAGES if find_spec(name) is None]
    versions = {}
    for module, package in PACKAGES.items():
        try:
            versions[module] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            if module != 'cv2':
                versions[module] = None
                continue
            try:
                versions[module] = importlib.metadata.version('opencv-python-headless')
            except importlib.metadata.PackageNotFoundError:
                versions[module] = None
    return dict(python=list(version), python_supported=version >= (3, 11),
                missing=missing, recorded_installed_versions=versions,
                ready=version >= (3, 11) and not missing,
                numerically_validated=False, platform=platform.platform(),
                machine=platform.machine(), processor=platform.processor())


if __name__ == '__main__':
    result = check()
    print(json.dumps(result, indent=2))
    sys.exit(0 if result['ready'] else 1)
