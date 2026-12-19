# qmmr-lab

Mô phỏng đồ chơi của bài báo **"QMMR: Quantum-Inspired Redundancy Control
for Retrieval-Augmented Generation"** (Sánchez-Bellido, Consuegra-Ayala,
Muñoz & Lloret, arXiv:2612.28510, nộp 17/12/2026):
https://arxiv.org/abs/2612.28510

## Bài toán

RAG retrieve-then-rerank: từ N passage ứng viên chọn K passage vừa liên
quan tới query vừa ít trùng lặp, để context window hữu hạn không bị đốt
vào các bản gần-trùng. Bài báo so bốn chiến lược: No-MMR (chỉ relevance
của cross-encoder BGE), Classical MMR
(`λ·rel − (1−λ)·max cos`, λ=0,6 chọn trên validation bằng chính
Classical MMR), QMMR-pure (thay mọi cosine bằng fidelity
`|⟨ψᵢ|ψⱼ⟩|² = cos²` ước lượng bằng SWAP test 1.200 shots, sau khi PCA
embedding 768 → 32 chiều) và QMMR-inspired (tập đã chọn là density
matrix `ρ_S`, redundancy là `⟨ψᵢ|ρ_S|ψᵢ⟩` = **trung bình** cos² tới tập
đã chọn thay vì max). Trên 6 dataset tóm tắt, redundancy ngữ nghĩa giảm
tới 35,9% (extractive) / 46,5% (abstractive) so với No-MMR, đổi lại
BERTScore giảm vừa; QMMR-pure giảm redundancy mạnh nhất trên tin tức
extractive, Classical MMR mất ít chất lượng nhất và thắng cân bằng ở
hầu hết abstractive; LLM tự nó đã là bộ chuẩn hoá redundancy ở tóm tắt
ngắn. Bài báo tự ghi ở phần future work là chưa tách được thành phần
nào gây khác biệt: bình phương similarity, gộp mean thay max, giảm
chiều PCA, hay nhiễu shot.

Repo này tách đúng bốn thành phần đó ở quy mô đồ chơi có ground truth:
query gán trọng số cho 30 fact ẩn (6 chủ đề × 5 fact), mỗi passage phủ
một tập con fact, embedding là tổng chuẩn hoá các vector fact đã phủ +
thành phần chung bất đẳng hướng (cosine cặp passage ~0,49 như embedding
thật) + nhiễu. Chất lượng thật = độ phủ fact có trọng số, redundancy =
cosine cặp trung bình, cân bằng H = trung bình điều hoà của chất lượng
và `1 − R` (công thức 8 của bài báo). Oracle liệt kê toàn bộ tập con K
(134.596 tập tại N=24, K=6) cho frontier Pareto và regret chính xác.
Không có LLM/embedding thật: số liệu tuyệt đối không so với bài báo,
chỉ so cơ chế và thứ hạng.

## Chạy

```bash
python3 -m unittest discover -s tests -v          # 27 test
PYTHONPATH=. python3 benchmarks/bench_qmmr.py     # 15 bảng, ~43 giây
```

## Phát hiện chính (đo được)

- **Tái lập hướng của bài báo tại λ=0,6.** No-MMR Q=0,655 R=0,519
  H=0,551; Classical MMR Q=0,705 R=0,464 (−10,7%) H=0,605; QMMR-pure
  Q=0,586 (−10,6%) R=0,388 (**−25,3%**, bài báo tới −35,9%) H=0,592;
  QMMR-inspired Q=0,562 R=0,406 (−21,7%) H=0,570. Quantum giảm
  redundancy mạnh nhất nhưng trả giá chất lượng — đúng đánh đổi bài báo
  mô tả. Khác biệt: chất lượng đồ chơi là độ phủ fact nên MMR cổ điển
  *tăng* Q (đa dạng = phủ thêm fact), trong khi BERTScore của bài báo
  giảm nhẹ vì metric chồng lấp thưởng sự lặp lại.
- **K lớn thì quantum vượt classical — khớp DUC (K=12).** H tại
  K=3/6/9/12: classical 0,520/0,605/0,637/0,651, pure
  0,455/0,592/**0,651/0,674**, inspired 0,454/0,570/0,621/0,660.
  Bài báo cũng thấy QMMR-pure thắng cân bằng trên DUC 2006/2007
  (K=12) còn classical thắng các dataset K=3/5.
- **Nguồn relevance là biến gây nhiễu lớn nhất, không phải redundancy.**
  Tách thành phần (λ=0,6): relevance cross-encoder cho H≈0,60–0,61 với
  mọi cách gộp redundancy; relevance cos² (quantum) chỉ H≈0,57–0,59.
  Bài báo đổi *cả hai* cùng lúc: classical dùng điểm BGE, quantum dùng
  fidelity embedding. Trong mọi hàng, `max_cos2` là cách gộp tốt nhất
  và **mean luôn thua max** (0,600–0,580 so 0,610–0,588): density
  matrix pha loãng một bản trùng lặp duy nhất theo 1/|S| (kiểm chứng
  giải tích trong test), nên inspired mang sẵn một handicap cơ chế.
- **cos² mất dấu là bẫy chết người.** Chèn passage đối cực với query
  (cos≈−1, fidelity≈1, relevance thật ~0): 4 passage như vậy thì cả hai
  bản quantum chọn **cả 4/6** chỗ, H sụp 0,579 → 0,407; 8 passage thì
  chọn 6/6, H=0,036. Classical chọn ~0,2/6 (vẫn bị hút nhẹ vì max cos
  âm thành thưởng). Embedding thật hiếm khi đối cực với query, nhưng
  fidelity không phân biệt được "giống hệt" với "ngược hẳn" — một
  passage phủ định mạnh có thể trông như khớp hoàn hảo.
- **PCA 32 chiều gây hại nhiều hơn cả nhiễu shot.** Explained variance
  0,947 tại m=16, 1,000 tại m=32, nhưng H pure vẫn chỉ 0,497–0,499 so
  0,584 không PCA (Q sụp 0,588 → 0,482): phép chiếu có trừ trung bình
  đổi hẳn hình học cosine mà tiêu chí dựa vào, và bài báo áp PCA chỉ
  cho hai bản quantum. Đây là biến gây nhiễu thứ hai chưa được tách.
- **SWAP test 1.200 shots vẫn chọn khác bản exact 35% tập.** Trùng khớp
  tập chọn với exact: 10 shots 0,247; 200 shots 0,453; 1.200 shots
  0,653; nhưng H chỉ mất 0,591 → 0,582 tại 1.200 shots và 0,543 tại 10
  shots — nhiễu shot chủ yếu xáo trộn giữa các lựa chọn gần ngang nhau.
  Chi phí thì không ngang: cấu hình DUC (N=150, K=12) cần 11.128 mạch
  SWAP × 1.200 = **13,4 triệu shots** cho một query, chưa kể chuẩn bị
  trạng thái O(d) mỗi mạch (bài báo đo >200 giây/query khi mô phỏng).
- **Độ phức tạp bài báo ghi cho classical là bản ngây thơ.** Phụ lục C
  ghi MMR cổ điển O(N·K²) lần đánh giá similarity vì tính lại max từ
  đầu; cập nhật tăng dần (chỉ so ứng viên với passage vừa chọn) cho
  O(N·K) — tại N=150, K=12 là 1.734 so 9.394 lần, ít hơn 5,4 lần.
  Ngược lại QMMR-inspired như viết (dạng toàn phương `vᵀρv`) tốn
  O(d²) mỗi ứng viên: 1.022,8 triệu flops tại d=768 so 1,33 triệu của
  bản Gram tăng dần tương đương toán học — "O(N·K) lần đánh giá" giấu
  hệ số d. Cả hai phía đều cài được ở O(N·K·d); lợi thế tiệm cận biến
  mất khi hai bên cùng cài khéo.
- **Quantum chỉ thắng khi embedding bất đẳng hướng mạnh.** Thành phần
  chung 0 → 1,5 (cos cặp trung bình 0,114 → 0,708): tại common=0,
  redundancy của pure (0,189) và inspired (0,251) còn *cao hơn* No-MMR
  (0,180) — bình phương co nhỏ hình phạt ở cosine nhỏ; tại common=1,5
  quantum vượt classical (H 0,435/0,441 so 0,414). Cơ chế cos² khuếch
  đại khác biệt ở vùng cosine lớn, đúng vùng embedding thật sinh sống,
  nhưng không phải lợi thế phổ quát.
- **λ=0,6 của bài báo không tối ưu cho ai trong đồ chơi, nhưng chuyển
  giao λ không phải vấn đề.** λ tối ưu riêng: classical 0,2 (H=0,659),
  pure/inspired 0,3 (0,609/0,614); áp λ của classical cho quantum gần
  như không mất gì (0,609/0,604), trong khi λ=0,6 mất 0,017–0,044 cho
  mọi chiến lược. Thang cos² tự nó đã đổi điểm cân bằng hiệu dụng.
- **LLM chuẩn hoá redundancy: tái lập.** Extractive R trải
  0,388–0,519 giữa bốn chiến lược; qua bộ sinh abstractive đồ chơi
  (khử trùng fact, ngân sách 8 fact) R co về 0,286–0,308 và thứ hạng
  chất lượng vẫn do classical dẫn (Q=0,357) — khoảng cách reranker
  hẹp lại đúng như bài báo kết luận. Cắt ngắn extractive còn 3 passage
  thì Q của quantum sụp mạnh nhất (0,365 so 0,481 classical) vì thứ tự
  chọn của quantum dồn relevance xuống sau.
- **Oracle cho thấy trần còn xa và leo đồi rẻ thắng mọi reranker.**
  Oracle H=0,662 (frontier Pareto ~16 điểm/134.596 tập); regret H:
  classical 0,089, pure 0,086, inspired 0,103, No-MMR 0,128. Greedy
  biết ground truth đạt 0,641, và chỉ cần leo đồi đổi-chỗ trên H thật
  từ điểm xuất phát classical là chạm 0,660 — gần oracle. Purity
  `Tr(ρ²)` tương quan 0,985 với redundancy thật nhưng −0,711 với H:
  nó đo độ trùng, không đo cân bằng.
- **Nhiễu cross-encoder là điểm giao nhau.** rel_noise 0 → 0,4:
  classical H 0,601 → 0,573, pure đứng yên 0,591 và vượt classical từ
  rel_noise≈0,2. Quantum không dùng cross-encoder nên miễn nhiễm —
  nhưng cũng vì thế nó không bao giờ hưởng tín hiệu relevance mạnh
  nhất trong pipeline.

Lưu ý đồ chơi: chất lượng = độ phủ fact (thưởng đa dạng) khác BERTScore
(thưởng chồng lấp), relevance cross-encoder là bản nhiễu của relevance
thật, bộ sinh abstractive khử trùng hoàn hảo. Phần đáng tin là các
phân tách cơ chế có oracle/test giải tích: mean pha loãng 1/|S|, cos²
mất dấu, đếm phép tính, phương sai SWAP test, và thứ hạng khi đổi từng
thành phần một.

## Cấu trúc

- `qmmr_lab/core.py` — sinh instance fact ẩn, bốn chiến lược + selector
  tổng quát tách thành phần, SWAP test binomial, PCA (Jacobi tự cài),
  oracle liệt kê tập con + frontier Pareto, greedy utility, leo đồi
  đổi-chỗ, bộ sinh abstractive/extractive cắt ngắn, đếm chi phí.
- `tests/test_core.py` — 27 test: density redundancy = dạng toàn
  phương, mean pha loãng 1/k, cos² mất dấu, phương sai SWAP test khớp
  nhị thức, PCA/Jacobi, oracle trội mọi chiến lược, frontier Pareto.
- `benchmarks/bench_qmmr.py` — 15 bảng trên.

## English summary

Toy simulation of arXiv:2612.28510 (QMMR: quantum-inspired redundancy
control for RAG). A latent-fact generative model (weighted fact
coverage = quality, mean pairwise cosine = redundancy, harmonic-mean
balance as in the paper) with an exact subset-enumeration oracle
separates the four ingredients the paper lists as un-isolated: squared
similarity, mean-vs-max aggregation, PCA dimensionality reduction, and
SWAP-test shot noise. It reproduces the paper's direction (QMMR-pure
cuts redundancy 25.3% at a 10.6% quality cost; quantum overtakes
classical MMR at K=9–12 as on DUC; an abstractive generator collapses
the redundancy spread). The largest confound is the relevance source —
classical MMR uses cross-encoder scores while the quantum variants use
embedding fidelity — followed by PCA (H 0.499 vs 0.584 without it, even
at full rank, because centring changes the cosine geometry). Mean
aggregation always loses to max (a single duplicate is diluted by
1/|S|), cos² is sign-blind (4 antipodal passages hijack 4/6 slots,
H 0.579→0.407; 8 hijack all 6), 1,200 SWAP shots still change 35% of
the selected set at 13.4M shots per DUC-sized query, and the paper's
O(N·K²) classical complexity is the naive accounting — incremental
updates give O(N·K) for both sides, while the density-matrix quadratic
form hides a factor d (1,022.8M vs 1.33M flops at d=768).
