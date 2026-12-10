"""Quick test to verify trailing slash bug."""

import os
import tempfile
from foxnaught.files import make_write_file, make_read_file

# Create temp directory
base = tempfile.mkdtemp()
print(f"Base directory: {base}")
print(f"Has trailing slash: {base.endswith(os.sep)}")

# Test with base that has trailing slash (simulate the bug)
base_with_slash = base + os.sep
print(f"\nBase with trailing slash: {base_with_slash}")

write = make_write_file(base_with_slash)
read = make_read_file(base_with_slash)

# Try to write a file
result = write("test.txt", "hello")
print(f"\nWrite result: {result}")

# Try to read it back
content = read("test.txt")
print(f"Read result: {content}")

if "Error:" in result or "Error:" in content:
    print("\n❌ BUG CONFIRMED: Trailing slash causes sandbox error!")
else:
    print("\n✅ No bug with trailing slash")
