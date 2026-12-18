# Game DLLs translated with the executable (framework/win64/win64.mk MODULES).
MODULES = bink2w64
bink2w64_FILE = bink2w64.dll
bink2w64_OPTS = --rebase 162000000 --no-abi-trim
bink2w64_CFLAGS = -DRT_TSO=0
