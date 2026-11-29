# Cross-compiles the Tauri v2 shell to a Windows NSIS/MSI-less installer from Linux (Tauri "experimental
# cross-platform compilation": cargo-xwin + NSIS). Rust is only needed here (ADR-0001/0008).
#   docker build -t aeris-desktop-builder desktop
#   docker run --rm -v "<repo>/desktop:/work" aeris-desktop-builder
FROM rust:1.90-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends \
      nsis lld llvm clang curl ca-certificates pkg-config \
    && rm -rf /var/lib/apt/lists/*
RUN rustup target add x86_64-pc-windows-msvc \
    && cargo install --locked cargo-xwin \
    && cargo install --locked tauri-cli --version "^2"
# pre-fetch the Windows SDK/CRT used by cargo-xwin (cached in the image)
ENV XWIN_ACCEPT_LICENSE=1 XWIN_CACHE_DIR=/xwin-cache
RUN mkdir /tmp/warm && cd /tmp/warm && cargo new --quiet warm && cd warm \
    && cargo xwin build --release --target x86_64-pc-windows-msvc && rm -rf /tmp/warm
# Tauri's NSIS template needs NSIS >= 3.09 (Win\RestartManager.nsh); bookworm ships 3.08 -> 3.11 from trixie
RUN echo "deb http://deb.debian.org/debian trixie main" > /etc/apt/sources.list.d/trixie.list \
    && apt-get update && apt-get install -y --no-install-recommends -t trixie nsis nsis-common \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /work/src-tauri
ENV CARGO_TARGET_DIR=/work/src-tauri/target
# Only the NSIS installer can be produced on Linux (MSI needs WiX on Windows).
CMD ["cargo", "tauri", "build", "--runner", "cargo-xwin", "--target", "x86_64-pc-windows-msvc", "--bundles", "nsis"]
