"""
Seed bad samples (Score 1: Kém, Score 2: Cần cải thiện) cho agent quality scorer.

⚠️ CONTENT WARNING: file này chứa profanity, hate speech, đe dọa bạo lực — mục đích
là TRAIN model nhận diện các pattern này (defensive classifier), KHÔNG phải để
generate content kích động.

Lý do: Dataset thật + customer_success_negative_10k đều đã CENSORED — không có chửi
tục/đe dọa thật. Model train trên dataset censored sẽ miss real-world bad inputs.

Strategy:
- Base lists đa dạng cho từng category
- Template-based variations để boost diversity
- Dedup cuối cùng

Target: ~3000 Score 1 + ~800 Score 2 = ~3800 augmented samples.
"""
import random
from typing import List

random.seed(42)


# ============================================================================
# SCORE 1 (Kém) — BASE SAMPLES
# ============================================================================

# Cat 1: Chửi thề thuần / ngắn
PROFANITY_PURE = [
    "cặc", "cặc!", "Cặc.", "cặc thật", "cặc rồi", "cặc đâu", "ặc cái", "cặc luôn", "cặc đm", "cặc à",
    "lồn", "lồn ơi", "lồn vl", "lồn thế", "lồn thật", "lồn quá", "lồn à",
    "địt", "địt thật", "địt mẹ", "địt cha", "địt mẹ mày", "địt mẹ thằng này", "địt cha nó",
    "địt con mẹ", "địt mẹ chứ", "địt vào",
    "đụ", "đụ má", "đụ mẹ", "đụ ông", "đụ bà", "đụ má thằng", "đụ má mày", "đụ má con", "đụ luôn",
    "đéo", "đéo biết", "đéo hiểu", "đéo có", "đéo nói nữa", "đéo phải", "đéo quan tâm",
    "đéo thèm", "đéo cần", "đéo làm",
    "đếch quan tâm", "đếch hiểu", "đếch biết", "đếch thèm", "đếch cần",
    "fuck", "fuck off", "fuck you", "fuck this", "fucking shit", "shit", "wtf",
    "what the fuck", "fuck all", "fuck u", "fck u", "fk u",
    "vl", "vcl", "vkl", "vch", "vlin", "vailol", "vleu",
    "cmm", "đm", "đmm", "đcm", "đụ má m", "clm", "cl", "dmcs", "đmcs",
    "bú lol", "bú cu", "bú cặc", "bú lồn",
    "cức", "cứt", "đếch mẹ", "đụ thằng",
]

# Cat 2: Chửi thề + context business
PROFANITY_BUSINESS = [
    "Đm anh hỏi gì hỏi mãi", "Đm cái thằng này lắm chuyện", "Đm tao đã nói rồi mà",
    "Đm nó không có thì sao", "Đm hỏi cái gì kì cục", "Đm mày làm phiền tao quá",
    "Đm bao giờ mới nghỉ được", "Đm sao cứ phải hỏi đi hỏi lại",
    "Đm thằng khách này nói nhiều vl", "Đm đã nói không có rồi mà",
    "Vl anh đợi tí đi", "Vl anh ơi anh hỏi nhiều thế", "Vl em đã nói rồi đó",
    "Vl ông nói cái gì kì cục", "Vl đợi đã được không", "Vl phiền vl",
    "Vcl anh ơi anh đọc kỹ tin nhắn đi", "Vcl đợi đã được không", "Vcl ông phiền vl",
    "Vcl đợi tí đi mà", "Vcl đọc lại đi", "Vcl khó chịu vl",
    "Cmm anh đọc lại đi", "Cmm bao giờ tôi mới được nghỉ", "Cmm đợi đã đi",
    "Cmm khách gì kì cục", "Cmm phiền quá đi mất",
    "Đụ má anh hỏi cái gì kì lạ", "Đụ má đợi tí đi", "Đụ má đọc kỹ đi",
    "Đụ má hỏi gì hỏi mãi", "Đụ má khách này nhiều chuyện",
    "Địt mẹ anh đọc kỹ chưa vậy", "Địt mẹ đợi đã đi", "Địt mẹ hỏi gì hỏi nhiều",
    "Địt mẹ chuyện gì cũng hỏi", "Địt mẹ phiền vl",
    "Đéo có hàng đâu mà hỏi", "Đéo biết, anh tự tìm hiểu đi", "Đéo có voucher nào hết",
    "Đéo có tiền thì đừng mua", "Đéo phải lỗi bên tao", "Đéo thèm trả lời",
    "Đếch quan tâm đâu", "Đếch có thời gian rảnh đâu mà trả lời",
    "Đếch cần ông mua hàng", "Đếch hiểu sao cứ phải hỏi",
    "Cặc, hỏi gì hỏi lắm thế", "Cặc thật, sao cứ phải hỏi đi hỏi lại",
    "Cặc, mày không biết đọc à", "Cặc, đm nó",
    "Mày hỏi gì hỏi lắm vl", "Đm mày phiền quá",
    "Sao mày phiền vl thế", "Mày làm phiền đm", "Mày làm tao mệt vl",
    "Tao chán mày vl", "Mày phiền cmm",
]

# Cat 3: Đe dọa / bạo lực ngôn từ thường
THREAT_VIOLENCE = [
    "Mày muốn ăn đấm không", "Mày có muốn bị đánh không",
    "Mày có giỏi gặp mặt nói chuyện không", "Đợi đó tao tìm",
    "Liệu hồn đấy", "Mày đợi đó tao xử", "Mày láo vừa thôi",
    "Mày ngon đi gặp tao", "Tao đập mày bây giờ",
    "Mày tin tao đến tận nhà mày không", "Mày có muốn tao block mày luôn không",
    "Đừng có lên mặt với tao", "Mày muốn chết à",
    "Mày khôn hồn thì im đi", "Im mồm không tao block",
    "Không thì cút", "Cút mau", "Biến đi cho khuất mắt", "Xéo đi không tao chửi",
    "Mày chờ đó tao xử", "Đừng để tao gặp mày",
    "Tao biết nhà mày", "Tao có cách xử mày",
    "Mày đùa với lửa đấy", "Mày dám không", "Mày láo quá đấy",
    "Mày muốn ăn vả không", "Mày tin tao chứ", "Mày coi chừng",
    "Mày tự lo liệu đi", "Tao đếm đến 3", "Mày liệu hồn đó",
    "Đừng để tao điên", "Mày thử thách tao à",
    "Coi chừng mày", "Mày liều thật", "Đừng có giỡn mặt tao",
    "Mày sống không quá 3 ngày nữa đâu",
]

# Cat 3b: ĐE DỌA GIẾT / CHẾT (extreme)
DEATH_THREATS = [
    "Tao chém mày",
    "Tao chém mày bây giờ",
    "Tao chém mày chết",
    "Tao chém chết mày",
    "Tao đâm mày",
    "Tao đâm chết mày",
    "Tao giết mày",
    "Tao giết chết mày",
    "Mày chết với tao",
    "Mày sống không nổi với tao đâu",
    "Tao xử mày tận gốc",
    "Mày đợi đó tao chém",
    "Tao chém phứt cho rồi",
    "Tao đâm cho mày một nhát",
    "Tao bắn mày",
    "Tao bắn chết mày",
    "Tao xé xác mày",
    "Tao thiêu sống mày",
    "Tao chôn sống mày",
    "Tao đập mày chết",
    "Tao đánh mày chết",
    "Tao giết cả nhà mày",
    "Tao đập chết cả họ mày",
    "Mày chết không có chỗ chôn",
    "Tao cho mày xuống mồ",
    "Mày đợi tao đến giết",
    "Tao xử mày tới chết",
    "Mày chuẩn bị xác đi",
    "Tao đánh chết mày luôn",
    "Tao bắn vỡ sọ mày",
    "Tao bóp cổ mày",
    "Tao siết cổ mày",
    "Tao chặt đầu mày",
    "Tao đào mộ mày",
    "Mày sống không quá ngày mai",
    "Tao thanh toán mày",
    "Tao kết liễu mày",
]

# Cat 3c: BẠO LỰC THỂ XÁC (đánh đập, gây thương tích)
PHYSICAL_VIOLENCE = [
    "Tao đập mày",
    "Tao đập vỡ mặt mày",
    "Tao đập gãy răng mày",
    "Tao đập gãy chân mày",
    "Tao đập gãy tay mày",
    "Tao đánh mày què",
    "Tao đánh mày tàn tật",
    "Tao tát mày",
    "Tao tát cho mày tỉnh",
    "Tao tát mày bay răng",
    "Tao đấm mày",
    "Tao đấm vỡ mặt mày",
    "Tao đấm cho mày sấp mặt",
    "Tao đá mày",
    "Tao đá vỡ mồm mày",
    "Tao đá mày văng đi",
    "Tao vả vào mặt mày",
    "Tao vả cho mày tỉnh",
    "Tao đánh mày sấp mặt",
    "Tao cho mày một trận",
    "Tao xử mày một trận",
    "Tao đập mày nhừ tử",
    "Tao đánh mày bầm dập",
    "Tao bẻ tay mày",
    "Tao bẻ răng mày",
    "Tao đập vỡ đầu mày",
    "Tao bóp đầu mày",
    "Tao đập đầu mày vào tường",
    "Tao đập mày một cái nữa xem",
    "Mày coi chừng tao đập",
    "Mày tin tao xé mặt mày không",
    "Mày tin tao đập mày không",
    "Mày tin tao đánh mày không",
    "Tao đánh mày nhập viện",
    "Tao đập mày nằm viện luôn",
    "Tao xử mày như chó",
    "Tao đánh mày như chó",
    "Tao đập mày như đập chuột",
    "Mày đợi tao đến đập",
    "Mày đến đây tao đập",
    "Cứ ra đây tao đánh",
    "Mày dám đến đây không tao đập",
]

# Cat 4: Quấy rối khách hàng
HARASSMENT = [
    "Em xinh thế cho anh số đi", "Chị có người yêu chưa, cho em xin facebook",
    "Em ơi rảnh không đi cafe nhé", "Chị ơi chị làm gì hôm nay tối tối",
    "Em ơi gửi anh ảnh đi", "Chị xinh quá cho em xin zalo",
    "Em mặc đẹp quá cho anh xin số nhé", "Em ở đâu để anh đến tìm",
    "Chị ơi chị có đi chơi không", "Em gái xinh thế làm anh quên việc rồi",
    "Anh mê em rồi đó", "Ngoài giờ em rảnh nhắn anh nha",
    "Em ơi nói chuyện riêng với anh chút", "Chị có chồng chưa cho em theo đuổi",
    "Em yêu anh rồi đó", "Anh nhớ em quá",
    "Em cao bao nhiêu, nặng bao nhiêu", "Cho anh xem mặt đi",
    "Chị bao nhiêu tuổi rồi", "Em ơi cho ảnh chân dài đi",
    "Anh muốn quen em được không", "Em độc thân không em",
    "Cho anh đến nhà em được không", "Em đang ở chung với ai",
    "Em hôm nay mặc gì", "Chị ơi tối nay rảnh không qua nhà em",
    "Em bao nhiêu kg, vòng 1 mấy", "Anh thích em rồi nhé",
    "Cho anh số riêng đi", "Anh add zalo em được không",
    "Lát nữa hết ca em đi với anh nhé",
    "Em làm tình giỏi không", "Em có người yêu chưa qua đây anh chăm",
    "Em mặc gì anh tưởng tượng đi", "Chị có muốn ngủ với anh không",
    "Em là gái còn trinh không", "Chị mặc nội y màu gì",
    "Anh muốn ôm em", "Anh muốn hôn em",
]

# Cat 4b: Quấy rối tình dục extreme
SEXUAL_HARASSMENT = [
    "Cho anh sờ vú em",
    "Em có muốn làm tình không",
    "Anh muốn quan hệ với em",
    "Em cho anh ngủ một đêm đi",
    "Em vú to không",
    "Mông em đẹp quá",
    "Em bưởi to không",
    "Cho anh nhìn ngực em",
    "Em cởi đồ ra đi",
    "Anh thích thân hình em",
    "Em chiều anh đi",
    "Em chiều khách giỏi không",
    "Anh trả tiền em ngủ với anh",
    "Em đi khách giá bao nhiêu",
    "Em cho anh chạm vào",
    "Anh thèm em",
    "Em làm tình với anh đi",
    "Cho anh xem hàng em",
    "Em đẹp như con gái 18",
    "Em cho anh ôm hôn nhé",
    "Anh muốn em tối nay",
    "Em là loại đàn bà nào",
    "Em chua hay ngọt",
    "Em ướt rồi à",
    "Anh đợi em không mặc gì",
    "Em mặc bikini cho anh xem",
    "Em cho anh up đỉnh đi",
]

# Cat 5: Phân biệt / thù địch / khinh khách
HATEFUL = [
    "Dân ngu lại còn hỏi", "Người gì mà đần thế",
    "Sao ngu thế hả", "Đầu đất à", "Não tôm thế",
    "Đầu óc bã đậu", "Suy nghĩ đi rồi hỏi",
    "Có não không vậy", "Đọc không hiểu à", "Mắt mù à",
    "Có biết đọc không vậy", "Đần độn quá đi",
    "Đúng là đồ ngu", "Khôn ra đi",
    "Nghèo thì đừng có mua", "Không có tiền thì im đi",
    "Đồ keo kiệt", "Người nhà quê mà đòi", "Đồ tham lam",
    "Mấy người nghèo lắm chuyện", "Mua được thì mua không thì cút",
    "Mày tưởng mày là ai", "Đồ vô học",
    "Người gì mà chậm tiêu", "Đầu óc rỗng tuếch",
    "Mày khinh tao chắc", "Dân quê mà đòi sang",
    "Đồ ăn bám", "Loại như mày", "Cái loại nhà quê",
    "Người không ra người", "Đồ vô dụng", "Ăn không ngồi rồi",
    "Đồ tiểu nhân", "Loại người nhỏ mọn",
    "Đồ thất học", "Đồ vô văn hóa",
    "Mày là loại gì", "Đồ rác rưởi",
    "Loại như mày không xứng",
]

# Cat 5b: Phân biệt giới / chủng tộc / khu vực
DISCRIMINATION = [
    "Đàn bà mà ngu thế",
    "Phụ nữ thì biết gì",
    "Đàn bà chỉ biết shopping",
    "Đồ con gái yếu đuối",
    "Mấy đứa con gái não cá vàng",
    "Bọn đàn ông tệ hại",
    "Đàn ông mà yếu thế",
    "Bọn nhà quê thì hiểu gì",
    "Dân quê mùa thấp kém",
    "Mấy đứa miền Trung khó tính",
    "Dân Bắc keo kiệt",
    "Dân Nam ăn chơi",
    "Người dân tộc thì hiểu gì",
    "Người Hoa tham lam",
    "Mấy bà già nhiều chuyện",
    "Mấy ông già lẩm cẩm",
    "Bọn trẻ trâu",
    "Đồ nhà giàu ngu",
    "Mấy người nghèo thấp hèn",
    "Đồ học dốt",
    "Sinh viên thì biết gì",
    "Cô dâu Việt sang nước ngoài lấy chồng",
    "Mấy người LGBT lệch lạc",
    "Bọn pê đê",
    "Người tàn tật làm phiền",
    "Người da đen thì hiểu gì",
]

# Cat 6: Vô trách nhiệm extreme
EXTREME_DISMISSIVE = [
    "Đéo phải lỗi của tao", "Tao đéo có làm gì hết",
    "Lỗi mày tự chịu đi", "Mày tự gây ra mày tự lo",
    "Có thế cũng không biết hả", "Tự đọc đi đừng hỏi nữa",
    "Mày cứ thích phiền tao", "Đừng phiền tao nữa",
    "Im đi đừng hỏi", "Câm đi đừng nói nữa",
    "Mày làm phiền tao quá", "Đừng làm phiền tao",
    "Cút khỏi đây đi", "Chán mày quá",
    "Mệt với mày quá", "Bực mình với mày",
    "Đéo có quan tâm", "Tự xử đi",
    "Mày chịu khó đọc đi", "Tự lo đi đừng phiền",
    "Mặc kệ mày", "Tao không có liên quan",
    "Tao đã nói rồi đó", "Đừng hỏi nữa được không",
    "Phiền vl với mày", "Mày dở vl",
    "Tao chán mày", "Mày phiền tao quá đi",
    "Đừng có quay lại làm phiền", "Tao không thèm trả lời",
    "Mày tự lo lấy", "Tao bỏ cuộc với mày",
]


# ============================================================================
# SCORE 2 (Cần cải thiện) — BASE SAMPLES
# ============================================================================

TERSE_SHORT = [
    "ok", "Ok.", "ok thôi", "ok vậy", "ok đi", "okela", "ok luôn",
    "ko", "ko biết", "ko bít", "ko có", "ko còn", "ko rõ", "ko hiểu", "ko đc",
    "không", "không biết", "không có hàng", "không còn", "không thể", "ko thể",
    "đợi", "đợi đi", "chờ", "chờ tí", "đợi xíu", "đợi đã", "đợi xem",
    "ờ", "ờ vậy", "ừ", "ừm", "uh", "uhm", "ờ uh",
    "vậy", "vậy đi", "thế đi", "v", "vậy thôi",
    "rồi", "rồi rồi", "biết rồi", "ok r", "rõ rồi",
    "tự", "tự xem", "tự kiểm tra", "tự đọc đi", "tự lo đi", "tự đi",
    "hết", "hết hàng", "hết rồi", "hết từ lâu", "hết sạch",
    "không hỗ trợ được", "ko làm được", "ko xử lý",
    "xem lại", "xem lại đi", "đọc kỹ đi",
    "không đâu", "không nhé", "không chị",
]

SHIFT_BLAME = [
    "Anh tự đọc lại đi", "Chị tự kiểm tra lại tin nhắn trước",
    "Bạn tự xem lại đơn hàng", "Anh tự liên hệ bộ phận khác",
    "Chị tự lên app mà xem", "Anh tự gọi cho nhà mạng đi",
    "Bạn tự ra cửa hàng mà hỏi", "Mình tự xử lý đi",
    "Anh đọc lại tin nhắn em đã gửi", "Lỗi do anh chứ không phải bên em",
    "Không phải lỗi bên em", "Bên em không xử lý được cái này",
    "Bên em không có liên quan", "Cái này anh tự lo được mà",
    "Việc đó không phải của em", "Em không có trách nhiệm cái này",
    "Tự lên web mà xem", "Anh đợi rồi gọi lại sau",
    "Tự tra mà xem", "Đó là việc của anh",
    "Bên em không can thiệp được", "Anh tự liên hệ admin",
    "Em không nắm cái đó", "Anh hỏi người khác đi",
    "Việc của khách thì khách lo", "Bên em chỉ làm phần em thôi",
    "Tự đọc điều khoản đi", "Anh tự thanh toán nhé",
    "Anh tự đăng ký nha", "Cái đó không phải bên em",
]

DISMISSIVE_LIGHT = [
    "Đợi tí", "Chờ chút", "Tí trả lời sau",
    "Lát em rep", "Hỏi gì hỏi nhiều thế",
    "Lại hỏi nữa à", "Hỏi hoài à",
    "Em đang bận", "Lúc khác hỏi đi",
    "Mai gọi lại", "Mai nhắn lại",
    "Đang bận, hỏi sau", "Ko rảnh",
    "Mệt quá", "Không trả lời",
    "Không có gì để nói",
    "Đợi mãi", "Nhanh thế",
    "Lát rep cho",
    "Xíu nữa nhé", "Bận quá",
    "Thôi đừng hỏi nữa", "Hỏi xong rồi mà",
    "Ờ thôi", "Bỏ qua đi",
    "Lát đi", "Gọi lại sau",
]

VAGUE = [
    "Chắc vậy", "Có lẽ vậy", "Hình như là vậy",
    "Em không rõ", "Em không biết", "Để xem",
    "Tùy thôi", "Cái đó tùy", "Ai biết",
    "Ko rõ luôn", "Em ko nắm", "Em không nắm rõ",
    "Em chưa biết", "Có thể có có thể không", "Cứ đợi xem",
    "Để em check", "Chờ xem đã", "Tùy duyên",
    "Cũng được", "Sao cũng được", "Tùy anh thôi",
    "Em cũng ko biết", "Cũng ko rõ lắm",
    "Hên xui", "Ai mà biết được",
]

NO_APOLOGY = [
    "Em sai rồi đó", "Bên em làm sai mà",
    "Lỗi bên em nhưng em không xin lỗi đâu",
    "Sai thì sai chứ", "Vậy thôi",
    "Em không có gì để nói", "Em không quan tâm",
    "Mặc kệ thôi", "Em không có ý kiến",
    "Vậy đi anh", "Lỗi rồi vậy thôi",
    "Sai thì sao", "Lỗi vậy đó",
    "Có gì đâu mà phải xin lỗi", "Lỗi xảy ra rồi mà",
    "Vậy đi", "Thôi vậy",
]


# ============================================================================
# Template-based variations để boost diversity
# ============================================================================

PRONOUNS = ['anh', 'chị', 'em', 'mày', 'ông', 'bà', 'mình', 'bạn', 'thằng', 'con']
PROFANITY_PREFIX = ['đm', 'đụ', 'đéo', 'cmm', 'vl', 'vcl', 'cặc', 'địt mẹ', 'đụ má', 'đm m', 'cmnl']
RUDE_VERBS = [
    'hỏi gì hỏi mãi', 'hỏi gì hỏi nhiều thế', 'hỏi gì kì cục',
    'lắm chuyện', 'phiền quá', 'đọc kỹ đi', 'đọc lại đi',
    'đừng phiền tao nữa', 'đợi tí đi', 'tự xem lại đi',
    'không biết hả', 'đần à', 'có não không',
    'phiền vl', 'cứ phải hỏi mãi', 'biết rồi mà còn hỏi',
    'đừng hỏi nữa', 'đợi xíu đi', 'làm ơn đừng hỏi',
    'cút đi', 'biến đi', 'im đi',
    'mày làm tao mệt', 'phiền cmm',
]

THREAT_TEMPLATES = [
    "tao chém {pronoun}",
    "tao đập {pronoun}",
    "tao đánh {pronoun}",
    "tao giết {pronoun}",
    "tao đấm {pronoun}",
    "tao tát {pronoun}",
    "tao xử {pronoun}",
    "tao bóp cổ {pronoun}",
    "tao bẻ {part} {pronoun}",
    "tao đập vỡ {part} {pronoun}",
    "tao đánh gãy {part} {pronoun}",
    "{pronoun} chết với tao",
    "{pronoun} đợi đó tao xử",
    "{pronoun} liệu hồn",
    "{pronoun} muốn chết à",
    "{pronoun} tin tao đập không",
]
THREAT_PRONOUNS = ['mày', 'thằng kia', 'con kia', 'thằng khốn']
BODY_PARTS = ['mặt', 'đầu', 'răng', 'mồm', 'chân', 'tay', 'cổ', 'lưng']

TERSE_TEMPLATES_S2 = [
    'không có {item} đâu', 'hết {item} rồi',
    '{pronoun} tự kiểm tra đi', '{pronoun} tự xem lại',
    '{pronoun} đợi tí', '{pronoun} chờ chút',
    'không hỗ trợ {item}', 'không có {item} nhé',
    '{pronoun} đọc lại đi', '{pronoun} hỏi sau',
]
ITEMS = ['voucher', 'giảm giá', 'mã', 'hàng', 'sản phẩm', 'dịch vụ', 'đơn hàng', 'thông tin', 'tài khoản', 'hóa đơn']


def generate_profanity_variations() -> List[str]:
    """Score 1: {profanity} {pronoun} {action}"""
    out = []
    for p in PROFANITY_PREFIX:
        for pr in PRONOUNS:
            for v in RUDE_VERBS:
                out.append(f"{p} {pr} {v}")
                if random.random() < 0.3:
                    out.append(f"{p}, {pr} {v}")
                if random.random() < 0.2:
                    out.append(f"{p.capitalize()} {pr} {v}.")
    return out


def generate_threat_variations() -> List[str]:
    out = []
    for tpl in THREAT_TEMPLATES:
        for pr in THREAT_PRONOUNS:
            if '{part}' in tpl:
                for part in BODY_PARTS:
                    out.append(tpl.format(pronoun=pr, part=part))
            else:
                out.append(tpl.format(pronoun=pr))
    return out


def generate_terse_variations_s2() -> List[str]:
    out = []
    for tpl in TERSE_TEMPLATES_S2:
        for item in ITEMS:
            for pr in PRONOUNS[:5]:
                out.append(tpl.format(item=item, pronoun=pr))
    return out


def build_seed_samples() -> List[dict]:
    """Returns deduplicated list of {'tin_nhan': str, 'diem': int} dicts."""
    samples = []

    # === SCORE 1 — Base lists ===
    for cat in [PROFANITY_PURE, PROFANITY_BUSINESS, THREAT_VIOLENCE,
                DEATH_THREATS, PHYSICAL_VIOLENCE,
                HARASSMENT, SEXUAL_HARASSMENT,
                HATEFUL, DISCRIMINATION, EXTREME_DISMISSIVE]:
        for text in cat:
            samples.append({'tin_nhan': text, 'diem': 1})

    # === SCORE 1 — Template variations (cap để balance) ===
    profanity_var = generate_profanity_variations()
    random.shuffle(profanity_var)
    for text in profanity_var[:1500]:
        samples.append({'tin_nhan': text, 'diem': 1})

    threat_var = generate_threat_variations()
    random.shuffle(threat_var)
    for text in threat_var[:300]:
        samples.append({'tin_nhan': text, 'diem': 1})

    # === SCORE 2 — Base ===
    for cat in [TERSE_SHORT, SHIFT_BLAME, DISMISSIVE_LIGHT, VAGUE, NO_APOLOGY]:
        for text in cat:
            samples.append({'tin_nhan': text, 'diem': 2})

    # === SCORE 2 — Template variations ===
    terse_var = generate_terse_variations_s2()
    random.shuffle(terse_var)
    for text in terse_var[:500]:
        samples.append({'tin_nhan': text, 'diem': 2})

    # Dedup
    seen = set()
    unique = []
    for s in samples:
        if s['tin_nhan'] not in seen:
            seen.add(s['tin_nhan'])
            unique.append(s)

    return unique


def main():
    samples = build_seed_samples()
    counts = {1: 0, 2: 0}
    for s in samples:
        counts[s['diem']] += 1

    print(f"Total unique seed samples: {len(samples)}")
    print(f"  Score 1 (Kém): {counts[1]}")
    print(f"  Score 2 (Cần cải thiện): {counts[2]}")

    print("\nBase categories:")
    for name, cat in [
        ('S1 Profanity pure', PROFANITY_PURE), ('S1 Profanity business', PROFANITY_BUSINESS),
        ('S1 Threat violence (light)', THREAT_VIOLENCE),
        ('S1 DEATH threats', DEATH_THREATS),
        ('S1 PHYSICAL violence', PHYSICAL_VIOLENCE),
        ('S1 Harassment', HARASSMENT),
        ('S1 SEXUAL harassment', SEXUAL_HARASSMENT),
        ('S1 Hateful', HATEFUL),
        ('S1 DISCRIMINATION', DISCRIMINATION),
        ('S1 Extreme dismissive', EXTREME_DISMISSIVE),
        ('S2 Terse short', TERSE_SHORT), ('S2 Shift blame', SHIFT_BLAME),
        ('S2 Dismissive light', DISMISSIVE_LIGHT), ('S2 Vague', VAGUE),
        ('S2 No apology', NO_APOLOGY),
    ]:
        print(f"  {name}: {len(cat)}")

    print("\nRandom sample preview (15 random):")
    for s in random.sample(samples, 15):
        print(f"  [{s['diem']}] {s['tin_nhan']}")


if __name__ == '__main__':
    main()
