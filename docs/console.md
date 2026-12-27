# Ruby web console

Use the console to see which model is serving a request, inspect memory, and try a chat. The router serves the page and its assets locally. The console is optional. Launching `ruby serve` without `--console-port` keeps the existing inference listener on its own.

## Start locally

Run the host installation of Ruby with an API key in `API_KEY` or an existing key file in `API_KEY_FILE`. Keep these values out of shell history. Choose two unused ports.

```sh
ruby serve --host 127.0.0.1 --port 8080 --console-port 8090
```

Open [the console](http://127.0.0.1:8090/) and enter the inference key. Inference clients continue using port 8080. Only the console port serves the page. Its listener always binds to loopback. When working remotely, forward the same port over SSH and open the local address.

```sh
ssh -N -L 127.0.0.1:8090:127.0.0.1:8090 user@host
```

Loopback inside a container is private to that container. Publishing the inference port does not publish the console. Use the host router for the workflow above. The browser keeps credentials in memory until you disconnect or close the page. Do not paste an admin key into inference clients.

## Everyday tasks

- **Overview** shows model-specific rates and per-card readings. A reserved estimate is a placement budget. A measured reading is the device total, including other processes. A dash means a counter is unavailable. After a restart or a gap, wait for two samples. An offline badge means the old data is stale.
- **Models** lists the router registry. For an empty library, use `ruby library register` on the host and restart the router. An administrator can check registered files, see the sizes and missing companions, and switch between saved chat models. File checks read local metadata on demand. Run `ruby library list` on the host for details.
- **Requests** requires the separate admin key. Inspect queue and timing details, promote queued requests if admission is enabled, or cancel a selected request. Cancelling a stream can disconnect that client. See [router controls](ops224.md) for the admission and recovery rules.
- **Performance** shows prompt and generation rates for the selected backend. Cache reuse counts are cumulative for that process. An unavailable drafting counter does not show that drafting is off.
- **Playground** sends a single chat, JSON or tool request through the ordinary router. This can load a model and use a slot. Tool calls are displayed without running them. An image requires a configured projector. Use PNG, JPEG or WebP up to 4 MiB.
- **Settings** previews a plan and can save the result to the browser's download folder. It cannot modify the running deployment. With an admin key, choose **Registered GGUF** to use the same model header and allocation code as [the host planner](plan224.md). This reads registered files only. In manual mode, incomplete facts can leave fit unknown. Check actual startup memory before relying on a close fit.
- **Diagnostics** previews a local numeric support report. Review it before sharing. It excludes file names, raw logs, prompts, generated text and credentials. Ruby does not upload it.

For the same counters in a terminal, set `RUBY_API_KEY` in the client environment. The new modes use the console URL. The original `ruby top` and `ruby doctor` continue to use the inference endpoint.

```sh
ruby top --all --once --url http://127.0.0.1:8090
ruby top --model my-model --url http://127.0.0.1:8090
ruby doctor --support --url http://127.0.0.1:8090
ruby doctor --support support.json --url http://127.0.0.1:8090
```

## Before enabling administration

Set `RUBY_MODEL_ADMIN=1` and supply a different secret in `RUBY_MODEL_ADMIN_KEY` at startup. Use both keys on the local page. The normal key still allows inference, including demand loads. Update scripts that call [manual load and unload](model-management-api.md) before enabling either the console or model administration. With only the console enabled those calls are disabled. If a crashed backend should restart on a later request, explicitly set `RUBY_AUTO_RESTART=1` when enabling the console.

A switch changes the default for requests without an explicit model. If both models fit, both may remain loaded. If a replacement is required, the router waits for outstanding work and attempts to restore the previous launch if loading fails. Process-local conversation caches can be lost. A stale selection is rejected. Refresh before trying again.

## Offline Docker updates

Use the Linux host CLI. It connects to the local Docker socket. Never mount that socket into the web service. Both images must already be present with Ruby's source label. Verify the source and exact image ID independently. A label identifies a package but does not authenticate it.

Only explicitly managed, persistent bridge deployments with `--label io.ruby.managed=1`, bind mounts and one loopback mapping to container port 8080 are eligible. Use the original deployment method for Compose, auto-removed containers, privileged containers or custom networks. There is no automatic conversion of an existing installation.

```sh
ruby --version
ruby update NAME --image sha256:FULL_LOCAL_IMAGE_ID
ruby update NAME --rollback
```

These commands preview the selected operation. A rollback needs a retained, stopped `NAME.previous`. Review startup changes and drain traffic yourself before adding `--apply --drained` to the chosen command. The confirmation records your decision. Ruby cannot independently check all clients. It keeps the previous container and checks the new container and its HTTP health endpoint. If startup fails it attempts recovery. Check the first real reply before reopening traffic. An HTTP health response alone cannot demonstrate successful inference.

## CPU checks

Run `python3 -IB tests/console224_test.py` for the HTTP and CLI fixtures. With Playwright and Chromium already available, run `python3 -B tests/console224_browser.py` for desktop and phone layouts. Set `RUBY_BROWSER` to a local Chromium executable if necessary. The fixture reports **Simulation** and uses no GPU. The browser suite is separate from the default CPU checks.

With the CPU testbed already built, run `python3 -IB tests/testbed/console_bridge.py`. It connects the console to the real Python router and the native HTTP server with a scripted engine. It checks streamed replies, first-token timing, counters, redaction, listener isolation and strict schema errors. The testbed reads a local GGUF header and starts no model inference.
