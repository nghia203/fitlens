#!/usr/bin/env bash
# Đo llama.cpp (chỉ CPU) trên một VM Azure, lấy kết quả về reports/runs/, rồi xoá sạch VM.
#   az login   # một lần
#   tools/azure_bench.sh                                   # thử lần lượt CANDIDATES
#   CANDIDATES="koreacentral:Standard_E4s_v3" tools/azure_bench.sh
# Sau đó: uv run python3 tools/import_llama_bench.py reports/runs/<thư mục>/*.json --hardware-id <id>
set -euo pipefail

# Azure for Students: không dùng Spot (chỉ EA, Pay-as-you-go, Sponsored), chỉ được 5 region
# (policy "Allowed resource deployment regions"), quota 4 vCPU mỗi dòng máy, dòng v5 bằng 0.
# Máy 4 vCPU / 32 GiB (đủ cho Qwen3.6-35B-A3B Q4_K_M ~22 GB); region hay hết chỗ nên thử lần lượt.
CANDIDATES=${CANDIDATES:-"indonesiacentral:Standard_E4s_v3 koreacentral:Standard_E4s_v3 japaneast:Standard_E4s_v3
  eastasia:Standard_E4s_v3 koreacentral:Standard_E4as_v4 koreacentral:Standard_E4ds_v4"}
RG=""
ERR=$(mktemp)

# Xoá resource group dù script thành công hay lỗi giữa chừng: không để VM chạy tốn credit.
trap '[ -n "$RG" ] && { echo "Xoá $RG ..."; az group delete -n "$RG" --yes --no-wait; }' EXIT

for c in $CANDIDATES; do
  REGION=${c%%:*} SIZE=${c#*:}
  RG="fitlens-bench-$(date +%s)"
  echo "Thử $SIZE ở $REGION ..."
  az group create -n "$RG" -l "$REGION" -o none
  if az vm create -g "$RG" -n bench --image Ubuntu2404 --size "$SIZE" --os-disk-size-gb 64 \
       --admin-username azureuser --generate-ssh-keys --public-ip-sku Standard -o none 2>"$ERR"; then
    break
  fi
  grep -o 'Message: [^.]*' "$ERR" | head -1 || true
  az group delete -n "$RG" --yes --no-wait
  RG=""
done
[ -n "$RG" ] || { echo "Không tạo được VM ở mọi cặp trong CANDIDATES"; exit 1; }
OUT="reports/runs/azure-bench-$(date +%F)-${SIZE,,}"
IP=$(az vm show -d -g "$RG" -n bench --query publicIps -o tsv)
SSH=(ssh -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 "azureuser@$IP")

# Model 2026 có hồ sơ trong data/models. GGUF ghim theo commit + sha256: "repo commit file sha256".
"${SSH[@]}" 'bash -s' <<'REMOTE'
set -euo pipefail
sudo apt-get update -qq && sudo apt-get install -y -qq build-essential cmake git curl >/dev/null
git clone -q --depth 1 https://github.com/ggml-org/llama.cpp
cmake -S llama.cpp -B build -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF >/dev/null
cmake --build build -j"$(nproc)" --target llama-bench >/dev/null
mkdir -p out
while read -r repo commit f sha; do
  [ -s "out/${f%.gguf}.json" ] && continue  # đã đo (chạy lại sau khi rớt kết nối)
  curl -sSL -o "$f" "https://huggingface.co/$repo/resolve/$commit/$f"
  echo "$sha  $f" | sha256sum -c -
  ./build/bin/llama-bench -m "$f" -p 512 -n 128 -r 5 -ngl 0 -o json > "out/${f%.gguf}.json"
  rm "$f"
done <<'MODELS'
unsloth/Qwen3.5-4B-GGUF e87f176479d0855a907a41277aca2f8ee7a09523 Qwen3.5-4B-Q4_0.gguf 298fcb5fe7a77ccc79745ae24751560c5ac56874caff4bb39b1f2055bd72b8bb
unsloth/Qwen3.5-4B-GGUF e87f176479d0855a907a41277aca2f8ee7a09523 Qwen3.5-4B-Q8_0.gguf 10cc391b403021dd11c614679d2fd92f611c3681d29e29651b717316965d61e1
unsloth/Qwen3.5-9B-GGUF 3885219b6810b007914f3a7950a8d1b469d598a5 Qwen3.5-9B-Q4_0.gguf 17670346b4260ddcb0173965145155885024f3c9a4a24389a3370751edbcde24
unsloth/Qwen3.5-9B-GGUF 3885219b6810b007914f3a7950a8d1b469d598a5 Qwen3.5-9B-Q8_0.gguf 809626574d0cb43d4becfa56169980da2bb448f2299270f7be443cb89d0a6ae4
unsloth/Qwen3.6-35B-A3B-GGUF a483e9e6cbd595906af30beda3187c2663a1118c Qwen3.6-35B-A3B-UD-Q4_K_M.gguf ac0e2c1189e055faa36eff361580e79c5bd6f8e76bffb4ce547f167d53e31a61
MODELS
lscpu > out/lscpu.txt
free -m > out/free.txt
REMOTE

mkdir -p "$OUT"
scp -q "azureuser@$IP:out/*" "$OUT/"
echo "Kết quả: $OUT"
