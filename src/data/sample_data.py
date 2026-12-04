"""Dữ liệu mẫu tiếng Việt dùng để xem thử giao diện và khởi tạo tập tin tức thuần Việt."""

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


SAMPLE_ARTICLES: List[Dict[str, Any]] = [
    {"news_id": "VN001", "category": "công nghệ", "subcategory": "trí tuệ nhân tạo", "title": "Mô hình ngôn ngữ lớn mã nguồn mở chạy mượt trên laptop và điện thoại thông minh", "abstract": "Các nhóm nghiên cứu công bố kiến trúc transformer gọn nhẹ giúp xử lý suy luận phức tạp ngay trên thiết bị cá nhân mà không cần kết nối đám mây.", "train_clicks": 420},
    {"news_id": "VN002", "category": "công nghệ", "subcategory": "bán dẫn", "title": "Các tập đoàn bán dẫn mở rộng nhà máy chip 2nm đáp ứng nhu cầu máy chủ AI", "abstract": "Nhiều xưởng đúc chip hàng đầu công bố khoản đầu tư hàng tỷ USD nhằm giải quyết nút thắt đóng gói tiên tiến cho bộ tăng tốc trí tuệ nhân tạo.", "train_clicks": 380},
    {"news_id": "VN003", "category": "công nghệ", "subcategory": "an ninh mạng", "title": "Kiến trúc bảo mật Zero-Trust được triển khai rộng rãi tại hệ thống bệnh viện", "abstract": "Các cơ sở y tế áp dụng xác thực liên tục và mã hóa dữ liệu bệnh án điện tử nhằm ngăn chặn nguy cơ tấn công mã độc tống tiền.", "train_clicks": 265},
    {"news_id": "VN004", "category": "công nghệ", "subcategory": "robot", "title": "Robot tự hành tích hợp thị giác máy tính rút ngắn 40% thời gian phân loại kho vận", "abstract": "Doanh nghiệp logistics kết hợp mô hình nhận diện đa phương thức với tay gắp thông minh để xử lý đa dạng kiện hàng tự động.", "train_clicks": 240},
    {"news_id": "VN005", "category": "công nghệ", "subcategory": "phần mềm", "title": "Ngôn ngữ Rust tăng trưởng mạnh trong hạ tầng đám mây nhờ khả năng an toàn bộ nhớ", "abstract": "Nhiều đội ngũ kỹ sư chuyển dịch các dịch vụ lưu trữ và proxy độ trễ thấp sang Rust để loại bỏ lỗi rò rỉ bộ nhớ.", "train_clicks": 295},
    {"news_id": "VN006", "category": "công nghệ", "subcategory": "dữ liệu", "title": "Cơ sở dữ liệu vector kết hợp tìm kiếm ngữ nghĩa nâng cao độ chính xác trợ lý ảo doanh nghiệp", "abstract": "Kiến trúc truy xuất lai giữa embedding dày đặc và tìm kiếm từ khóa giúp giảm đáng kể tình trạng ảo giác thông tin.", "train_clicks": 360},
    {"news_id": "VN007", "category": "tài chính", "subcategory": "thị trường", "title": "Ngân hàng trung ương giữ định hướng lãi suất linh hoạt khi lạm phát hạ nhiệt dần", "abstract": "Lợi suất trái phiếu ổn định trở lại sau khi biên bản cuộc họp chính sách tiền tệ ghi nhận thị trường lao động cân bằng.", "train_clicks": 460},
    {"news_id": "VN008", "category": "tài chính", "subcategory": "đầu tư", "title": "Các quỹ đầu tư dài hạn đẩy mạnh rót vốn vào hạ tầng lưới điện và năng lượng sạch", "abstract": "Danh mục quỹ hưu trí ưu tiên các dự án truyền tải điện và hệ thống pin lưu trữ quy mô lớn nhằm tạo dòng tiền bền vững.", "train_clicks": 310},
    {"news_id": "VN009", "category": "tài chính", "subcategory": "fintech", "title": "Mạng lưới thanh toán xuyên biên giới tức thời giúp giảm phí chuyển tiền cho doanh nghiệp xuất khẩu", "abstract": "Các hành lang thanh toán số mới kết nối trực tiếp hệ thống bù trừ khu vực, rút ngắn thời gian xử lý giao dịch xuống còn vài giây.", "train_clicks": 215},
    {"news_id": "VN010", "category": "tài chính", "subcategory": "doanh nghiệp", "title": "Nhóm doanh nghiệp phần mềm đám mây ghi nhận tỷ lệ gia hạn hợp đồng tích cực", "abstract": "Báo cáo tài chính quý cho thấy khách hàng doanh nghiệp ưu tiên hợp nhất công cụ phân tích dữ liệu lên một nền tảng duy nhất.", "train_clicks": 275},
    {"news_id": "VN011", "category": "tài chính", "subcategory": "kinh tế vĩ mô", "title": "Chỉ số sản xuất công nghiệp PMI phục hồi khi chuỗi cung ứng điện tử ổn định trở lại", "abstract": "Khảo sát tại các khu công nghiệp ghi nhận đơn hàng xuất khẩu tăng đều và chi phí nguyên vật liệu đầu vào giảm nhẹ.", "train_clicks": 205},
    {"news_id": "VN012", "category": "thể thao", "subcategory": "bóng rổ", "title": "Chiến thuật ném ba điểm và phân tích dữ liệu không gian định hình vòng Playoff", "abstract": "Ban huấn luyện các đội bóng rổ chuyên nghiệp sử dụng hệ thống theo dõi vị trí cầu thủ để tối ưu hóa các góc dứt điểm.", "train_clicks": 440},
    {"news_id": "VN013", "category": "thể thao", "subcategory": "bóng đá", "title": "Lối chơi pressing tầm cao tiếp tục thống trị vòng tứ kết giải vô địch châu Âu", "abstract": "Các cầu thủ trẻ trưởng thành từ học viện đáp ứng cường độ chạy nước rút liên tục trong suốt chín mươi phút thi đấu.", "train_clicks": 395},
    {"news_id": "VN014", "category": "thể thao", "subcategory": "quần vợt", "title": "Ứng dụng cơ sinh học thể thao giúp tay vợt giảm chấn thương vai trên mặt sân cứng", "abstract": "Công nghệ ghi hình tốc độ cao hỗ trợ điều chỉnh kỹ thuật giao bóng và lịch trình hồi phục trước mùa giải Grand Slam.", "train_clicks": 190},
    {"news_id": "VN015", "category": "thể thao", "subcategory": "điền kinh", "title": "Giày chạy bộ đế carbon và tập huấn vùng cao đưa thành tích marathon tiến sát mốc hai giờ", "abstract": "Các chuyên gia sinh lý học vận động phân tích mức cải thiện hiệu suất tiêu thụ oxy cùng quy chuẩn kỹ thuật giày thi đấu.", "train_clicks": 230},
    {"news_id": "VN016", "category": "thể thao", "subcategory": "đua xe", "title": "Hiệu suất động cơ hybrid trở thành yếu tố quyết định chiến thuật đua dưới trời mưa", "abstract": "Kỹ sư đường đua tính toán cân bằng giữa chế độ thu hồi năng lượng pin và độ mòn lốp khi mặt đường trơn trượt.", "train_clicks": 210},
    {"news_id": "VN017", "category": "khoa học", "subcategory": "năng lượng", "title": "Pin mặt trời perovskite thế hệ mới vượt ngưỡng hiệu suất chuyển đổi 33 phần trăm", "abstract": "Các nhà khoa học vật liệu cải tiến lớp phủ chống ẩm giúp kéo dài tuổi thọ vận hành cho tấm pin lắp đặt trên mái nhà.", "train_clicks": 350},
    {"news_id": "VN018", "category": "khoa học", "subcategory": "vũ trụ", "title": "Kính thiên văn hồng ngoại phát hiện dấu hiệu hơi nước trên ngoại hành tinh ôn đới", "abstract": "Phân tích quang phổ khí quyển mở ra manh mối quan trọng về quá trình hình thành các hành tinh đất đá ngoài hệ Mặt Trời.", "train_clicks": 410},
    {"news_id": "VN019", "category": "khoa học", "subcategory": "vật lý lượng tử", "title": "Thử nghiệm sửa lỗi lượng tử giúp giảm tỷ lệ sai số qubit xuống dưới ngưỡng giới hạn", "abstract": "Bộ xử lý siêu dẫn dạng mô-đun trình diễn khả năng giải mã lỗi theo thời gian thực trên mảng qubit vướng víu.", "train_clicks": 325},
    {"news_id": "VN020", "category": "khoa học", "subcategory": "hải dương học", "title": "Đội tàu lặn tự hành lập bản đồ nhiệt độ đại dương sâu phục vụ dự báo khí hậu", "abstract": "Các thiết bị cảm biến truyền dữ liệu độ mặn và dòng hải lưu liên tục về trung tâm nghiên cứu khí tượng thủy văn.", "train_clicks": 180},
    {"news_id": "VN021", "category": "sức khỏe", "subcategory": "y học", "title": "Vaccine mRNA điều trị ung thư cá nhân hóa cho kết quả khả quan ở thử nghiệm giai đoạn ba", "abstract": "Liệu pháp kết hợp kháng nguyên đặc hiệu và thuốc ức chế điểm kiểm soát giúp giảm đáng kể tỷ lệ tái phát bệnh.", "train_clicks": 430},
    {"news_id": "VN022", "category": "sức khỏe", "subcategory": "dinh dưỡng", "title": "Nghiên cứu giấc ngủ chỉ ra lợi ích của việc duy trì khung giờ ăn uống cố định", "abstract": "Các chuyên gia dinh dưỡng lâm sàng ghi nhận mối liên hệ giữa nhịp sinh học ổn định với độ nhạy insulin và huyết áp.", "train_clicks": 340},
    {"news_id": "VN023", "category": "sức khỏe", "subcategory": "tâm lý", "title": "Ứng dụng trị liệu nhận thức hành vi giúp mở rộng tiếp cận chăm sóc sức khỏe tinh thần", "abstract": "Thử nghiệm có đối chứng cho thấy các bài hướng dẫn trên di động kết hợp tư vấn bác sĩ mang lại hiệu quả giảm lo âu bền vững.", "train_clicks": 250},
    {"news_id": "VN024", "category": "sức khỏe", "subcategory": "thể chất", "title": "Tập luyện aerobic cường độ vừa kết hợp kháng lực giúp tăng cường tuổi thọ tim mạch", "abstract": "Bác sĩ tim mạch thể thao khuyến nghị lịch tập cân bằng hàng tuần nhằm bảo toàn khối cơ và nâng cao sức bền.", "train_clicks": 285},
    {"news_id": "VN025", "category": "thế giới", "subcategory": "chính sách", "title": "Hội nghị quốc tế thống nhất bộ tiêu chuẩn kiểm định an toàn và minh bạch mô hình AI", "abstract": "Cơ quan quản lý và viện nghiên cứu nhiều nước thiết lập khung đánh giá chung về độ tin cậy của các mô hình trí tuệ nhân tạo.", "train_clicks": 370},
    {"news_id": "VN026", "category": "thế giới", "subcategory": "năng lượng", "title": "Hệ thống cáp điện ngầm kết nối điện gió ngoài khơi giúp cân bằng phụ tải mùa đông", "abstract": "Các tuyến truyền tải cao áp xuyên biển cho phép các quốc gia láng giềng chia sẻ nguồn điện tái tạo dư thừa.", "train_clicks": 245},
    {"news_id": "VN027", "category": "thế giới", "subcategory": "đô thị", "title": "Nhiều thành phố cải tạo hành lang đường sắt cũ thành tuyến xe đạp xanh rợp bóng cây", "abstract": "Quy hoạch đô thị xanh giúp giảm nhiệt độ bề mặt đường phố vào mùa hè và cắt giảm lượng xe cá nhân giờ cao điểm.", "train_clicks": 225},
    {"news_id": "VN028", "category": "giải trí", "subcategory": "điện ảnh", "title": "Các xưởng phim hoạt hình độc lập kết hợp đồ họa 2D và 3D cho tác phẩm chiếu rạp", "abstract": "Đạo diễn kết hợp nét vẽ tay truyền thống với công cụ dựng ánh sáng thời gian thực để tạo phong cách thị giác độc đáo.", "train_clicks": 290},
    {"news_id": "VN029", "category": "giải trí", "subcategory": "âm nhạc", "title": "Công nghệ âm thanh không gian tái hiện sống động không khí hòa nhạc trực tiếp tại nhà", "abstract": "Kỹ sư âm thanh sử dụng hệ thống thu đa hướng để giữ nguyên độ vang tự nhiên của khán phòng cho người nghe tai nghe.", "train_clicks": 195},
    {"news_id": "VN030", "category": "giải trí", "subcategory": "trò chơi", "title": "Dòng game nhập vai cốt truyện phân nhánh thắng lớn tại liên hoan trò chơi độc lập", "abstract": "Những studio quy mô nhỏ ghi dấu ấn nhờ hệ thống hội thoại tương tác sâu và cơ chế vật lý môi trường linh hoạt.", "train_clicks": 315},
    {"news_id": "VN031", "category": "đời sống", "subcategory": "du lịch", "title": "Xu hướng du lịch bằng tàu hỏa đêm qua vùng núi thu hút giới trẻ yêu thích trải nghiệm xanh", "abstract": "Các toa tàu nâng cấp khoang riêng tiện nghi mang đến hành trình ngắm bình minh qua những cung đường sắt di sản.", "train_clicks": 260},
    {"news_id": "VN032", "category": "đời sống", "subcategory": "kiến trúc", "title": "Chung cư trung tầng kết cấu gỗ kỹ thuật rút ngắn tiến độ thi công và giảm phát thải", "abstract": "Kỹ sư kết cấu thử nghiệm dầm gỗ ép chéo chống cháy cho các dự án nhà ở đô thị thân thiện môi trường.", "train_clicks": 220},
    {"news_id": "VN033", "category": "thể thao", "subcategory": "bóng đá", "title": "Đội tuyển Việt Nam chuẩn bị đội hình trẻ cho vòng loại giải bóng đá châu Á", "abstract": "Huấn luyện viên trưởng ưu tiên các cầu thủ có nền tảng thể lực tốt và khả năng chuyển đổi trạng thái nhanh giữa các tuyến.", "train_clicks": 405},
    {"news_id": "VN034", "category": "công nghệ", "subcategory": "chuyển đổi số", "title": "Trợ lý ảo xử lý ngôn ngữ tiếng Việt hỗ trợ tra cứu thủ tục hành chính công trực tuyến", "abstract": "Hệ thống hỏi đáp ngữ nghĩa giúp người dân tìm đúng biểu mẫu và hướng dẫn hồ sơ chỉ trong vài giây thao tác.", "train_clicks": 335},
    {"news_id": "VN035", "category": "tài chính", "subcategory": "chứng khoán", "title": "Dòng tiền nhà đầu tư cá nhân quay lại nhóm cổ phiếu công nghệ và bán lẻ tiêu dùng", "abstract": "Thanh khoản thị trường cải thiện rõ rệt trong phiên cuối tuần nhờ kỳ vọng tăng trưởng lợi nhuận quý tới.", "train_clicks": 355},
    {"news_id": "VN036", "category": "sức khỏe", "subcategory": "y tế dự phòng", "title": "Khám sức khỏe định kỳ kết hợp xét nghiệm tầm soát sớm giúp giảm chi phí điều trị dài hạn", "abstract": "Các bác sĩ khuyến cáo người trưởng thành theo dõi các chỉ số đường huyết, mỡ máu và huyết áp ít nhất mỗi năm một lần.", "train_clicks": 270},
]

SAMPLE_USERS: List[Dict[str, Any]] = [
    {"user_id": "nguoi_dung_cong_nghe", "label": "Độc giả Công nghệ & AI", "history": ["VN001", "VN002", "VN005", "VN006", "VN034"]},
    {"user_id": "nha_dau_tu_tai_chinh", "label": "Nhà đầu tư Tài chính & Kinh tế", "history": ["VN007", "VN008", "VN010", "VN011", "VN035"]},
    {"user_id": "nguoi_yeu_the_thao", "label": "Người hâm mộ Thể thao", "history": ["VN012", "VN013", "VN015", "VN024", "VN033"]},
    {"user_id": "doc_gia_khoa_hoc_suc_khoe", "label": "Độc giả Khoa học & Sức khỏe", "history": ["VN017", "VN018", "VN021", "VN022", "VN036"]},
    {"user_id": "doc_gia_da_chu_de", "label": "Độc giả Đa chủ đề", "history": ["VN004", "VN013", "VN027", "VN028", "VN031"]},
]


def load_sample_catalog_and_embeddings() -> Tuple[pd.DataFrame, np.ndarray, List[Dict[str, Any]]]:
    """Tạo DataFrame bài báo tiếng Việt, embedding LSA dự phòng và danh sách user mẫu."""
    df = pd.DataFrame(SAMPLE_ARTICLES)
    df["url"] = ""
    df["text"] = df.apply(
        lambda r: f"[{r['category']} - {r['subcategory']}] {r['title']} {r['abstract']}",
        axis=1,
    )

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b")
    tfidf = vectorizer.fit_transform(df["text"].tolist())
    n_comp = min(28, tfidf.shape[0] - 1, tfidf.shape[1] - 1)
    svd = TruncatedSVD(n_components=n_comp, random_state=42)
    dense = svd.fit_transform(tfidf)
    dense = normalize(dense, norm="l2").astype(np.float32)
    return df, dense, SAMPLE_USERS
