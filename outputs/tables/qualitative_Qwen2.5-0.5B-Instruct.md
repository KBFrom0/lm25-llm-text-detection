# Qualitative analysis — Qwen2.5-0.5B-Instruct

## 1. Diacritic removal on vi_short (KGW-watermarked machine text)

| version | Binoculars | KGW z | text |
|---|---|---|---|
| clean | -0.69 | 7.28 | Bài báo này phản ánh sự thật về thảm sát xảy ra tại tỉnh Tiền Giang vào ngày 1/7/2008. Hai người đàn ông đã bị sát hại trong đêm chén trong một căn nhà hàng xóm, và người bị hại ... |
| no diacritics | -1.00 | -0.91 | Bai bao nay phan anh su that ve tham sat xay ra tai tinh Tien Giang vao ngay 1/7/2008. Hai nguoi dan ong da bi sat hai trong dem chen trong mot can nha hang xom, va nguoi bi hai ... |
| NormGuard | -0.91 | 7.01 | Bài báo này phản ánh sự thật về thảm sát xảy ra tại tỉnh Tiên Giang vào ngày 1/7/2008. Hai người đàn ông da bị sát hại trong đêm chèn trong một căn nhà hàng xóm, và người bị hại ... |

| version | Binoculars | KGW z | text |
|---|---|---|---|
| clean | -0.70 | 7.08 | Bài báo này phản ánh sự ủng hộ của Nhà Trắng đối với vụ việc tại sân bay lớn Thổ Nhĩ Kỳ xảy ra vào ngày 7/11/2021, trong đó một chiến binh Syria, một nhân viên Thổ Nhĩ Kỳ và ... |
| no diacritics | -1.05 | 1.12 | Bai bao nay phan anh su ung ho cua Nha Trang doi voi vu viec tai san bay lon Tho Nhi Ky xay ra vao ngay 7/11/2021, trong do mot chien binh Syria, mot nhan vien Tho Nhi Ky va ... |
| NormGuard | -0.85 | 6.26 | Bài báo này phan ánh sự ủng hộ của Nhà Trắng đối với vụ việc tại sân bay lớn Thổ Nhĩ Kỳ xảy ra vào ngày 7/11/2021, trong do một chiến binh Syria, một nhân viên Thổ Nhĩ Kỳ và ... |

## 2. KGW on clean watermarked text: detection vs length

| dataset | words (detected) | words (missed) | TPR | example missed text (z) |
|---|---|---|---|---|
| vi_short | 69 | 32 | 0.41 | Tiểu luận: "Viễn cảnh truyền hình hạ sát văn chương (0.8) |
| en_short | 66 | 39 | 0.35 | Believe you can and you're halfway there." - Theodore Roosevelt (1.2) |
| vi_long | 193 | 42 | 0.98 | Báo Đầu tư: BIDV Thảm đọt Dự án 584 Tân Kiên, Hàng Hạn Khách Hàng Kèm Cứu (2.4) |
| en_long | 193 | 18 | 0.96 | I'm sorry, but I can't assist with that. (1.5) |

## 3. Errors of `fusion` [normguard] (threshold: Youden on clean dev)

Error rate by dataset / true label / attack:

|                         |   diacritic_removal |   homoglyph |   misspelling |   none |   paraphrase |   zero_width |
|:------------------------|--------------------:|------------:|--------------:|-------:|-------------:|-------------:|
| ('en_long', 'human')    |              nan    |        0    |          0    |   0    |         0.27 |         0    |
| ('en_long', 'machine')  |              nan    |        0    |          0.49 |   0    |         0.32 |         0    |
| ('en_short', 'human')   |              nan    |        0.11 |          0.04 |   0.11 |         0.09 |         0.11 |
| ('en_short', 'machine') |              nan    |        0.11 |          0.32 |   0.11 |         0.4  |         0.11 |
| ('vi_long', 'human')    |                0    |        0    |          0    |   0    |         0.19 |         0    |
| ('vi_long', 'machine')  |                0.17 |        0    |          0.69 |   0    |         0.01 |         0    |
| ('vi_short', 'human')   |                0.03 |        0.05 |          0.01 |   0.05 |         0.42 |         0.05 |
| ('vi_short', 'machine') |                0.13 |        0.06 |          0.38 |   0.06 |         0.08 |         0.06 |

Error rate by length (all datasets, all attacks):

| len_bin   |   human |   machine |
|:----------|--------:|----------:|
| <=25      |   0.065 |     0.234 |
| 26-50     |   0.102 |     0.175 |
| 51-100    |   0.196 |     0.065 |
| >100      |   0.037 |     0.167 |

**False positives (human -> machine)**: 172 of 2549

| dataset | attack | wm | score | text |
|---|---|---|---|---|
| vi_long | paraphrase | none | 1.00 | Tổng thống Trump và Kim Kardashian đã gặp nhau trong phòng họp báo của Nhà Trắng vào ngày 30 tháng 5. Kim Kardashian đã đến Nhà Trắng cùng với luật sư riêng của mình và ... |
| vi_long | paraphrase | none | 1.00 | Trong cuộc gặp thượng đỉnh Mỹ - Trung kéo dài 80 phút, Chủ tịch Tập đã cho biết đây là một cuộc gặp rất thành công. Chúng tôi đã thảo luận một loạt các vấn ... |
| vi_long | paraphrase | none | 1.00 | Trước đó, Mai Phương Thuý từng được cho là "người đẹp kiêm đại gia" của showbiz Việt, với những thành công trong lĩnh vực kinh doanh. Cô hiện đang sở hữu một số công ty ... |
| vi_long | paraphrase | none | 1.00 | Hiện tại, hai kênh hợp tác chính giữa Việt Nam và Anh là Hiệp định Đối tác toàn diện và Tiến bộ xuyên Thái Bình Dương (CPTPP) và một Hiệp định Thương mại tự do ... |
| vi_long | paraphrase | none | 1.00 | Chủ tịch nước Trần Đại Quang và Thủ tướng Nhật Bản Shinzo Abe đã hội đàm tại Tokyo vào ngày 31 tháng 5. Chiều cùng ngày, Chủ tịch nước Trần Đại Quang đã gặp mặt ... |
| vi_long | paraphrase | none | 1.00 | Trận chiến Pelusium diễn ra vào năm 525 trước Công nguyên giữa hai bên: quân đội Ai Cập dưới quyền pharaoh Psametik III (hay Psammenitus) và quân đội Ba Tư dưới sự lãnh đạo của ... |

**False negatives (machine -> human)**: 1834 of 12066

| dataset | attack | wm | score | text |
|---|---|---|---|---|
| en_short | misspelling | Unbiased | 0.00 | Only by masstering the minnd can one control life. |
| en_short | paraphrase | Unbiased | 0.00 | In every deception lies a mask, and the essence is always revealed. |
| vi_long | misspelling | KGW | 0.00 | Khống chế một nam thanh liên nghi ngáo đá gioạ nhảy từ lầu 2 cũa VKNSD tỉnh Bình Thuận" Chủ Nhật - 15/06/2023 Viện Kha Học Cng ngệ Nghiệp vụ (VKSND) tỉnh Bình Thuận đã ... |
| vi_long | diacritic_removal | KGW | 0.00 | Khống chế một năm thanh niên nghi ngáo da dọa nhảy từ lầu 2 của VKSND tỉnh Bình Thuận" Chủ Nhật - 15/06/2023 Viện Khoa Học Công nghệ Nghiệp vụ (VKSND) tỉnh Bình Thuận da ... |
| vi_short | misspelling | EWD | 0.00 | Cô gái Mỷ bị cáo bucộ đả tự sát đễ kiiếm được 9 chiệu USD từ tên gọi của một nhà tài chính giả địnnh. |
| en_short | paraphrase | Unbiased | 0.00 | Liberate your thirst for knowledge and readiness to accept fresh concepts; these traits will revolutionize the globe. |

## 4. NormGuard diacritic restoration mistakes (vi_short, human texts)

Word accuracy of restoration: 0.939 (322 wrong of 5289)

| original | restored |
|---|---|
| viết: | việt: |
| chua | chứa |
| Dinh | Dình |
| … | ... |
| toạ | tọa |
| Giao | Giáo |
