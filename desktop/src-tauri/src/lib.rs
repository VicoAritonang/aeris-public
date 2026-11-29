//! Tauri v2 shell for Aeris (ADR-0008): spawns the Python backend as a sidecar (`aeris-server serve --port N`),
//! waits for /api/health and points the main window at the backend-served web UI. No business logic here.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use tauri::menu::{Menu, MenuItem, Submenu};
use tauri::{Manager, RunEvent, Url, WebviewUrl, WebviewWindowBuilder, WindowEvent};
use tauri_plugin_opener::OpenerExt;
use tauri_plugin_shell::process::{CommandChild, CommandEvent};
use tauri_plugin_shell::ShellExt;

struct Backend {
    child: Mutex<Option<CommandChild>>,
    port: u16,
}

fn free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0")
        .and_then(|l| l.local_addr())
        .map(|a| a.port())
        .unwrap_or(8765)
}

fn healthy(port: u16) -> bool {
    match TcpStream::connect_timeout(&([127, 0, 0, 1], port).into(), Duration::from_millis(500)) {
        Ok(mut s) => {
            let _ = s.set_read_timeout(Some(Duration::from_secs(2)));
            let req = "GET /api/health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
            if s.write_all(req.as_bytes()).is_err() {
                return false;
            }
            let mut buf = String::new();
            let _ = s.read_to_string(&mut buf);
            buf.starts_with("HTTP/1.1 200")
        }
        Err(_) => false,
    }
}

fn workspace_dir() -> std::path::PathBuf {
    if let Ok(w) = std::env::var("AERIS_WORKSPACE") {
        return w.into();
    }
    dirs::home_dir().unwrap_or_else(|| ".".into()).join("aeris-workspace")
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_shell::init())
        .plugin(tauri_plugin_opener::init())
        .setup(|app| {
            let port = free_port();
            let ws = workspace_dir();
            let sidecar = app
                .shell()
                .sidecar("aeris-server")?
                .args(["serve", "--port", &port.to_string()])
                .env("AERIS_WORKSPACE", ws.to_string_lossy().to_string())
                .env("PYTHONIOENCODING", "utf-8")
                .env("AERIS_PARENT_PID", std::process::id().to_string());
            let (mut rx, child) = sidecar.spawn()?;
            app.manage(Backend { child: Mutex::new(Some(child)), port });

            // forward sidecar logs to stderr (visible in dev / when launched from a terminal)
            tauri::async_runtime::spawn(async move {
                while let Some(ev) = rx.recv().await {
                    if let CommandEvent::Stderr(line) | CommandEvent::Stdout(line) = ev {
                        eprintln!("[aeris-server] {}", String::from_utf8_lossy(&line).trim_end());
                    }
                }
            });

            // splash window (bundled static page) until the backend is healthy
            let splash = WebviewWindowBuilder::new(app, "main", WebviewUrl::App("index.html".into()))
                .title("Aeris - Autonomous Experimentation, Research, Inference & Science")
                .inner_size(1440.0, 920.0)
                .min_inner_size(1000.0, 650.0)
                .build()?;

            let handle = app.handle().clone();
            std::thread::spawn(move || {
                let t0 = Instant::now();
                while t0.elapsed() < Duration::from_secs(180) {
                    if healthy(port) {
                        if let Ok(url) = Url::parse(&format!("http://127.0.0.1:{port}/")) {
                            let _ = splash.navigate(url);
                        }
                        return;
                    }
                    std::thread::sleep(Duration::from_millis(400));
                }
                let _ = splash.eval("document.body.innerHTML='<h2 style=\"font-family:sans-serif;padding:2rem\">Aeris backend did not start within 3 minutes. Check that the aeris-server sidecar is present.</h2>'");
                let _ = handle;
            });

            // native menu: open workspace folder, settings, reload
            let open_ws = MenuItem::with_id(app, "open_ws", "Open workspace folder", true, None::<&str>)?;
            let settings = MenuItem::with_id(app, "settings", "Settings", true, None::<&str>)?;
            let reload = MenuItem::with_id(app, "reload", "Reload", true, Some("CmdOrCtrl+R"))?;
            let file = Submenu::with_items(app, "File", true, &[&open_ws, &settings, &reload])?;
            let menu = Menu::with_items(app, &[&file])?;
            app.set_menu(menu)?;
            app.on_menu_event(move |app, ev| {
                let port = app.state::<Backend>().port;
                match ev.id().as_ref() {
                    "open_ws" => {
                        let _ = app.opener().open_path(workspace_dir().to_string_lossy(), None::<&str>);
                    }
                    "settings" => {
                        if let (Some(w), Ok(u)) = (app.get_webview_window("main"), Url::parse(&format!("http://127.0.0.1:{port}/settings"))) {
                            let _ = w.navigate(u);
                        }
                    }
                    "reload" => {
                        if let Some(w) = app.get_webview_window("main") {
                            let _ = w.eval("location.reload()");
                        }
                    }
                    _ => {}
                }
            });
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building Aeris desktop");

    app.run(|handle, event| match event {
        // Closing the main window ends the app: stop the engine and exit explicitly (the event loop could otherwise
        // keep the process alive without windows). The sidecar also watches AERIS_PARENT_PID as a safety net.
        RunEvent::WindowEvent { label, event: WindowEvent::Destroyed, .. } if label == "main" => {
            stop_backend(handle);
            handle.exit(0);
        }
        RunEvent::ExitRequested { .. } | RunEvent::Exit => stop_backend(handle),
        _ => {}
    });
}

fn stop_backend(handle: &tauri::AppHandle) {
    if let Some(b) = handle.try_state::<Backend>() {
        if let Some(child) = b.child.lock().ok().and_then(|mut c| c.take()) {
            let _ = child.kill();
        }
    }
}
