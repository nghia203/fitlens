# allenai/Bolmo-7B-Stage1: blocker

Trạng thái hồ sơ: `candidate`. Ghim revision `36da45293c742c597728e2d0f3498ac10667188b`. Ngày 2026-12-08.

## Blocker (từ `tools/hf_fetch.py profile`)

- `BLOCKER: byte-level model with local encoder/decoder layers (xLSTM state, patch-level KV): not modelled by the engine`
- `BLOCKER: engine does not support attention=hybrid for model_type=bolmo`

## Nguyên nhân

- `model_type = bolmo` là model đọc theo byte. Ngoài các layer attention chính, model có local encoder (`num_local_encoder_layers`) và local decoder (`num_local_decoder_layers`) dùng mLSTM (xLSTM). Mỗi layer này giữ trạng thái hồi quy theo từng sequence; engine chưa tính trạng thái này (`modeling_bolmo.py`: `BolmoLocalLayer` → `BolmoXLSTMLayer(mLSTMLayer)`).
- Các layer attention chính chạy trên các đoạn (patch) do boundary predictor gộp từ nhiều byte, trong khi context đo bằng byte. Vì vậy công thức KV theo token của engine không áp dụng trực tiếp được.
- Trước 2026-12-08, `hf_fetch.py` coi model này là GQA thường nên cho lên `provisional`, và số KV có thể sai. Từ nay `hf_fetch.py` chặn mọi config có `num_local_encoder_layers` hoặc `num_local_decoder_layers`.

## Cần làm

- `/add-architecture bolmo`: nghiên cứu kích thước trạng thái mLSTM (thư viện `xlstm`) và tỉ lệ byte/patch, viết golden case `formula`, rồi profile lại.
