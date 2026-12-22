# Windows host to Mac and phone

Run on a trusted private network. Do not expose the demo to the public Internet. Example addresses are placeholders. This checklist is unexecuted until the deployment owner records evidence.

1. Windows host. Start Docker Desktop in Linux container mode. From the repo root check the engine and Compose configuration.

```powershell
docker version
docker compose -f backend/docker-compose.yml config --quiet
docker compose -f backend/docker-compose.yml up -d --build
docker compose -f backend/docker-compose.yml ps
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/models
Get-NetConnectionProfile
Get-NetIPConfiguration
```

2. Choose the active Wi-Fi adapter's IPv4 address, avoiding VPN, WSL and Docker virtual adapters. Uvicorn must listen on 0.0.0.0 inside the container. Publish host TCP 8000 to container 8000. If Silo uses that host port, map another free host port and update the client and firewall consistently.
3. First test the LAN address from the Mac browser or curl. If Windows Firewall blocks the connection, the owner can run this scoped rule in elevated PowerShell on a trusted Private profile. Do not disable the firewall or change a public network profile for convenience.

```powershell
New-NetFirewallRule -Name HieroglyphDemo8000 -DisplayName "Hieroglyph demo LAN" -Direction Inbound -Action Allow -Protocol TCP -LocalPort 8000 -Profile Private -RemoteAddress LocalSubnet
```

4. Connect the phone and Mac to the same Wi-Fi. Example BASE_URL is http://192.168.1.10:8000. Do not use localhost or 0.0.0.0 on a physical phone. Open /health and /models then try the [curl requests](API_CONTRACT.md). Check campus Wi-Fi client isolation if localhost works but peers fail. A tested private hotspot is a fallback.
5. On iOS provide a local network usage explanation and camera/photo permissions. Verify local HTTP policy on the target device. On Android verify Internet permission and narrowly scoped debug HTTP support. Keep exceptions confined to the local demo build. Native Flutter network failures are not fixed by wildcard CORS.
6. If Docker is delayed, run the same prepared backend from the repository root in the verified Windows environment after setting model/cache paths. Stop the conflicting listener first.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$env:HF_HUB_OFFLINE = '1'
python -m uvicorn app.main:app --app-dir backend --host 0.0.0.0 --port 8000 --workers 1
```

7. After the presentation stop Compose and remove only the temporary rule if you created it.

```powershell
docker compose -f backend/docker-compose.yml down
Remove-NetFirewallRule -Name HieroglyphDemo8000
```
