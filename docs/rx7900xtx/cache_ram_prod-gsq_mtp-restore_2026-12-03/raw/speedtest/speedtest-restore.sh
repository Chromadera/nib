#!/usr/bin/env bash
# usage: speedtest-restore.sh <image> <tag>   -> 6 conversations round-robin on 4 slots, 3 rounds, prod config, GPU1
IMG=$1; TAG=$2; PORT=18445
docker rm -f nib-speedtest >/dev/null 2>&1
docker run -d --name nib-speedtest --network host --device /dev/kfd --device /dev/dri/card1 --device /dev/dri/renderD129 \
  --group-add 44 --group-add 993 --security-opt seccomp=unconfined --ipc host -v <models dir>:/models:ro $IMG \
  serve -m /models/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf --mtp /models/mtp.safetensors --mmproj /models/mmproj-Inkling-2-Mini-Q8_0.gguf \
  --model-name inkling-2-mini --slots 4 -c 524288 --kv-type q4_1 --ubatch 1024 --sparse-pages 0 --cache-ram 14336 --host 127.0.0.1 --port $PORT >/dev/null
timeout 300 bash -c "until curl -sf localhost:$PORT/health >/dev/null; do sleep 3; done" || { echo "no health"; docker logs --tail 20 nib-speedtest; exit 1; }
ASK="Escribe un resumen detallado de unas 250 palabras." ASK2="Amplia el resumen con otras 250 palabras sobre aspectos no mencionados." MAXTOK=350 python3 convtest.py http://localhost:$PORT/v1/chat/completions 6 60000 3 <long text file> > speedtest-$TAG.out 2>&1
curl -s localhost:$PORT/health > speedtest-$TAG.health.json
docker logs nib-speedtest > speedtest-$TAG.serverlog.txt 2>&1
docker rm -f nib-speedtest >/dev/null
