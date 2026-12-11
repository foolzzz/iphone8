MACOS_APP ?= build/dist/iPhone8.app
IPHONE8_FIRMWARE ?= $(HOME)/.iphone8/Firmware/ios11-15G77

.PHONY: test macos-app probe-stock

test:
	cargo test --release --workspace

macos-app:
	bash macos/build-app.sh "$(MACOS_APP)"

probe-stock:
	cargo run --release --bin darwin64 -- probe-stock "$(IPHONE8_FIRMWARE)" /sbin/launchd
