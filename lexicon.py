# ============================================================
# lexicon.py - sentiment lexicon (english + chinese + slang)
# topic 1 - deep learning course design
# 深度学习课程设计
# ============================================================
# source & reference:
# - written with ai assistance for this course project
# - word lists are general english/chinese sentiment words + internet slang
# - reference: keras imdb dataset docs, general sentiment lexicon idea
# - why this file exists: the imdb model only knows top 10k english word ids,
#   so slang and chinese input need extra matching here
# ============================================================

# positive english words
# why: used to raise probability when these words appear in input
POSITIVE_EN = {
    "good", "great", "excellent", "amazing", "awesome", "wonderful", "fantastic",
    "brilliant", "superb", "outstanding", "perfect", "beautiful", "lovely", "nice",
    "enjoyable", "entertaining", "fun", "funny", "hilarious", "interesting",
    "captivating", "engaging", "gripping", "moving", "touching", "heartwarming",
    "inspiring", "uplifting", "impressive", "remarkable", "memorable", "charming",
    "delightful", "pleasant", "satisfying", "recommend", "recommended", "worth",
    "love", "loved", "loving", "like", "liked", "enjoy", "enjoyed", "favorite",
    "best", "better", "masterpiece", "classic", "gem", "treasure", "success",
    "successful", "winner", "winning", "solid", "strong", "smart", "clever",
    "original", "creative", "innovative", "fresh", "unique", "stunning", "gorgeous",
    "breathtaking", "spectacular", "epic", "legendary", "iconic", "flawless",
    "talented", "skilled", "skillful", "gifted", "professional", "polished",
    "happy", "joyful", "glad", "pleased", "thrilled", "excited", "exciting",
    "thrilling", "suspenseful", "intense", "powerful", "emotional", "deep",
    "meaningful", "thoughtful", "realistic", "believable", "convincing",
    "effective", "quality", "top", "super", "fine", "cool", "neat", "sweet",
    "warm", "friendly", "kind", "gentle", "tender", "romantic", "passionate",
    "energetic", "lively", "vibrant", "colorful", "bright", "clean", "sharp",
    "crisp", "smooth", "balanced", "consistent", "reliable", "trustworthy",
    "honest", "sincere", "genuine", "authentic", "brave", "courageous", "heroic",
    "noble", "admirable", "valuable", "precious", "star", "stellar", "positive",
    "optimistic", "hopeful", "promising", "encouraging", "comforting", "relaxing",
    "peaceful", "cheerful", "pleasure", "bliss", "dream", "magical", "fabulous",
    "marvelous", "splendid", "glorious", "magnificent", "grand", "unforgettable",
    "timeless", "rewatch", "must-watch", "must-see", "blockbuster", "hit",
    "sensation", "genius", "wise", "insightful", "helpful", "useful", "practical",
    "beneficial", "appealing", "attractive", "fascinating", "riveting", "compelling",
    "amusing", "pleasurable", "worthwhile", "worthy", "exemplary", "ideal",
    "impeccable", "spotless", "tidy", "orderly", "logical", "reasonable", "fair",
    "just", "harmonious", "serene", "calm", "quiet", "cozy", "comfortable",
    "convenient", "easy", "simple", "effortless", "seamless", "graceful", "elegant",
    "refined", "stylish", "modern", "novel", "inventive", "imaginative", "advanced",
    "cutting-edge", "futuristic", "sleek", "portable", "versatile", "flexible",
    "personalized", "aesthetic", "tasteful", "cinematic", "well-acted", "well-written",
    "well-directed", "heartfelt", "engrossing", "wholesome", "eye-opening",
    "mind-blowing", "jaw-dropping", "showstopping", "standout", "top-notch",
    "first-rate", "five-star", "high-class", "world-class"
}

# negative english words
# why: used to lower probability when these words appear in input
NEGATIVE_EN = {
    "bad", "terrible", "awful", "horrible", "dreadful", "atrocious", "abysmal",
    "worst", "worse", "poor", "mediocre", "boring", "bored", "dull", "tedious",
    "slow", "dragging", "long", "overlong", "tiresome", "exhausting", "tiring",
    "annoying", "irritating", "frustrating", "disappointing", "disappointed",
    "disappointment", "letdown", "failure", "failed", "flop", "disaster",
    "mess", "chaotic", "confusing", "confused", "unclear", "complicated",
    "predictable", "cliched", "repetitive", "redundant", "unnecessary",
    "waste", "wasted", "wasteful", "pointless", "meaningless", "useless",
    "worthless", "hopeless", "helpless", "powerless", "weak", "feeble", "frail",
    "fragile", "broken", "damaged", "defective", "faulty", "flawed", "imperfect",
    "ugly", "hideous", "grotesque", "monstrous", "horrid", "nasty", "vile",
    "disgusting", "gross", "revolting", "repulsive", "offensive", "vulgar",
    "rude", "impolite", "disrespectful", "insulting", "hate", "hated", "hating",
    "dislike", "disliked", "despise", "detest", "loathe", "abhor", "suck", "sucks",
    "sucked", "lame", "lousy", "crappy", "crap", "trash", "garbage", "rubbish",
    "junk", "stupid", "dumb", "idiot", "idiotic", "foolish", "silly", "ridiculous",
    "absurd", "nonsense", "nonsensical", "crazy", "insane", "mad", "clumsy",
    "awkward", "uncomfortable", "painful", "pain", "hurt", "hurts", "suffer",
    "suffering", "agony", "torture", "nightmare", "hell", "misery", "sad",
    "sadness", "depressing", "depressed", "gloomy", "dark", "bleak", "grim",
    "harsh", "cruel", "brutal", "savage", "violent", "bloody", "gory", "scary",
    "frightening", "terrifying", "horrifying", "creepy", "spooky", "freaky",
    "weird", "strange", "odd", "bizarre", "eerie", "unsettling", "disturbing",
    "troubling", "worrying", "alarming", "shocking", "appalling", "outrageous",
    "scandalous", "shameful", "shameless", "embarrassing", "embarrassed",
    "humiliating", "degrading", "wrong", "incorrect", "false", "fake", "phony",
    "fraud", "fraudulent", "cheat", "cheating", "cheater", "liar", "lying",
    "lie", "lies", "dishonest", "unfair", "unjust", "biased", "prejudiced",
    "ignorant", "uneducated", "illogical", "irrational", "unreasonable",
    "senseless", "empty", "hollow", "vacant", "blank", "barren", "sterile",
    "fruitless", "vain", "futile", "trivial", "petty", "minor", "insignificant",
    "irrelevant", "unimportant", "negligible", "trashy", "cheap", "cheesy",
    "tacky", "gaudy", "flashy", "crude", "coarse", "rough", "raw", "unpolished",
    "unfinished", "incomplete", "partial", "limited", "restricted", "narrow",
    "tight", "cramped", "crowded", "messy", "dirty", "filthy", "grimy", "sticky",
    "slimy", "moldy", "rotten", "spoiled", "stale", "expired", "dead", "lifeless",
    "flat", "bland", "tasteless", "flavorless", "insipid", "watery", "thin",
    "overcooked", "undercooked", "burnt", "soggy", "mushy", "greasy", "oily",
    "fatty", "heavy", "sickening", "nauseating", "vomit", "puke", "queasy",
    "dizzy", "faint", "exhausted", "tired", "sleepy", "drowsy", "lazy", "idle",
    "inactive", "passive", "apathetic", "indifferent", "uncaring", "cold",
    "heartless", "mean", "spiteful", "malicious", "vindictive", "bitter",
    "resentful", "jealous", "envious", "greedy", "selfish", "arrogant", "proud",
    "conceited", "boastful", "cocky", "smug", "snobbish", "condescending",
    "patronizing", "bossy", "domineering", "controlling", "manipulative",
    "deceptive", "deceitful", "sneaky", "sly", "cunning", "crafty", "scheming",
    "treacherous", "disloyal", "unfaithful", "betraying", "two-faced",
    "hypocritical", "insincere", "pretentious", "artificial", "unnatural",
    "forced", "stiff", "wooden", "robotic", "mechanical", "monotonous",
    "dry", "arid", "uninspired", "unimaginative", "unoriginal", "derivative",
    "copycat", "plagiarized", "stolen", "copied", "imitation", "mock", "parody",
    "spoof", "exaggerated", "overdone", "overacted", "melodramatic", "soapy",
    "corny", "hokey", "sappy", "schmaltzy", "sentimental", "mawkish",
    "saccharine", "syrupy", "unwatchable", "unbearable", "overhyped",
    "overrated", "underwhelming", "subpar"
}

# gen z english slang
# why: imdb model was trained on formal 2011 reviews,
# so slang like slay / mid / fire need extra handling from this list
POSITIVE_EN_SLANG = {
    "goat", "slay", "slayed", "fire", "lit", "based", "bussin", "vibe", "vibes",
    "vibing", "peak", "banger", "iconic", "mother", "ate", "served", "serve",
    "snatched", "glow", "glowing", "immaculate", "chefs kiss", "underrated",
    "no cap", "fr", "facts", "w", "win", "winning", "big w", "dub", "gg",
    "cracked", "sick", "dope", "rad", "boss", "killer", "smash", "bomb",
    "golden", "lowkey good", "lowkey fire", "highkey fire", "pog", "poggers",
    "chad", "gigachad", "sigma", "stan", "obsessed", "in love", "crying",
    "sobbing", "ugly crying", "dead", "dying", "hits different", "speechless",
    "no words", "literally me", "felt that", "too real", "relatable", "relate",
    "on point", "on fleek", "fleek", "yas", "yass", "yessir", "queen", "king",
    "baddie", "bop", "eargasm", "so good", "too good", "better than expected",
    "way better", "blown away", "mind blown", "jaw dropped", "mwah", "perfecto",
    "magnifique", "rewatchable", "binge-worthy", "five stars", "10/10",
    "peak fiction", "cooked well", "ate and left no crumbs", "serving looks",
    "main character energy", "rent free", "living rent free"
}

NEGATIVE_EN_SLANG = {
    "mid", "trash", "garbage", "cringe", "cringey", "cringy", "ratio", "ratioed",
    "l", "big l", "loss", "losing", "fail", "flopped", "clown", "clownish",
    "bum", "bummy", "boring af", "mid af", "trash af", "crap", "cringe af",
    "sus", "sussy", "malding", "seething", "cope", "copium", "hot garbage",
    "dumpster fire", "trainwreck", "car crash", "yikes", "oof", "big oof",
    "rip", "wack", "whack", "lame af", "basic", "meh", "idc", "idgaf",
    "dont care", "not it", "aint it", "not slay", "flop era", "skill issue",
    "git gud", "rekt", "destroyed", "demolished", "roasted", "clapped",
    "clown behavior", "sleep inducing", "slept through", "fell asleep",
    "put me to sleep", "waste of time", "waste of money", "waste of life",
    "dont watch", "dont recommend", "avoid at all costs", "skip",
    "regret watching", "want my money back", "want my time back", "walked out",
    "turned off", "lost interest", "bottom tier", "f tier", "d tier",
    "below mid", "subpar", "disappointing af", "hot mess", "total mess",
    "hard to watch", "couldnt finish", "dropped it", "gave up", "not worth it",
    "not worth the hype", "overrated af", "way overrated", "trash movie",
    "trash film", "trash show", "cringe movie", "cringe film", "0/10",
    "negative stars", "steaming pile", "cooked badly", "burnt toast",
    "clown moment", "ratio + l", "l + ratio", "pressed", "salty", "tilted"
}

# chinese words + xiaohongshu / douyin slang
# why: imdb model only knows english word ids,
# so chinese input is mapped to english keywords like good / bad first
POSITIVE_CN_WORDS = [
    "好看", "精彩", "喜欢", "推荐", "棒", "很好", "不错", "感动", "值得",
    "优秀", "出色", "完美", "漂亮", "美丽", "可爱", "有趣", "好玩", "搞笑",
    "幽默", "吸引人", "感人", "温暖", "励志", "震撼", "难忘", "迷人",
    "愉快", "满意", "爱", "喜爱", "享受", "最爱", "最好", "经典", "杰作",
    "成功", "扎实", "强大", "聪明", "原创", "创意", "新鲜", "独特",
    "惊艳", "华丽", "壮观", "史诗", "传奇", "有才华", "专业", "精致",
    "开心", "快乐", "高兴", "兴奋", "刺激", "紧张", "有力", "深刻",
    "有意义", "真实", "可信", "有效", "高质量", "顶级", "超级", "酷",
    "甜", "温柔", "浪漫", "热情", "活力", "生动", "多彩", "明亮", "干净",
    "流畅", "平衡", "可靠", "诚实", "真诚", "勇敢", "英雄", "高尚",
    "令人钦佩", "值得称赞", "有价值", "珍贵", "明星", "五星", "太棒了",
    "赞", "正面", "乐观", "有希望", "有前途", "舒适", "放松", "平静",
    "喜悦", "幸福", "天堂", "梦想", "神奇", "奇迹", "美妙", "不可思议",
    "辉煌", "壮丽", "宏伟", "雄伟", "宏大", "永恒", "重看", "必看",
    "大片", "热门", "轰动", "天才", "明智", "有见地", "启发", "有教育意义",
    "信息丰富", "有帮助", "有用", "方便", "实用", "有益", "有利", "支持",
    "欢迎", "吸引", "有吸引力", "引人入胜", "引人注目", "娱乐", "满足",
    "充实", "模范", "理想", "无瑕", "纯净", "整洁", "有序", "有条理",
    "系统", "逻辑", "合理", "健全", "合法", "公平", "公正", "客观",
    "和谐", "宁静", "安静", "温和", "适中", "简单", "轻松", "无缝",
    "优雅", "时尚", "现代", "当代", "新颖", "有想象力", "有远见", "进步",
    "先进", "前沿", "高科技", "未来", "光滑", "轻便", "便携", "多功能",
    "灵活", "可调", "个性化", "定制", "绝绝子", "yyds", "永远的神",
    "天花板", "封神", "神仙", "炸裂", "燃爆", "燃", "上头", "好上头",
    "太上头", "嗑到了", "磕到了", "磕死我了", "好嗑", "甜到齁", "甜炸了",
    "awsl", "破防了", "泪目", "泪崩", "哭了", "感动哭了", "哭死我了",
    "好看死了", "好看到爆", "好看哭", "xswl", "笑死", "笑死我了", "笑喷",
    "笑不活了", "笑到头掉", "笑疯", "哈哈哈", "爱了", "爱了爱了", "好爱",
    "太爱了", "我的菜", "本命", "安利", "强推", "强烈推荐", "必追", "必刷",
    "二刷", "三刷", "百看不厌", "神作", "神剧", "神片", "宝藏", "宝藏剧",
    "宝藏电影", "入股不亏", "不亏", "赚到", "赚翻了", "血赚", "值了",
    "值回票价", "没白看", "没白追", "质感", "有质感", "高级感", "氛围感",
    "氛围感拉满", "高级", "审美在线", "服化道在线", "演技在线", "演技炸裂",
    "演技爆棚", "全员在线", "画面美", "画面太美", "美哭了", "好美", "太美了",
    "颜值在线", "颜值爆表", "cp感", "好磕", "好甜", "太甜了", "甜宠",
    "小甜剧", "下饭剧", "下饭神器", "电子榨菜", "真香", "真香警告", "活久见",
    "爷青回", "回忆杀", "情怀", "燃起来了", "燃爆了", "热血", "热血沸腾",
    "停不下来", "一口气看完", "熬夜追", "真不错", "针不戳", "很不错",
    "挺好的", "还可以", "还行", "值得一看", "强烈安利", "按头安利",
    "都给我去看", "快去看", "冲冲冲", "冲鸭", "必冲", "相见恨晚", "被低估",
    "为什么不火", "不火天理难容", "小众但好看"
]

NEGATIVE_CN_WORDS = [
    "差", "难看", "无聊", "垃圾", "浪费", "不推荐", "烂", "太长", "睡着了",
    "不喜欢", "糟糕", "失望", "太差", "可怕", "恐怖", "极差", "最差",
    "更差", "差劲", "平庸", "枯燥", "乏味", "慢", "拖沓", "冗长", "烦人",
    "气人", "沮丧", "失败", "扑街", "灾难", "一团糟", "混乱", "困惑",
    "不清楚", "复杂", "可预测", "老套", "重复", "多余", "不必要", "无意义",
    "无价值", "绝望", "无助", "无力", "弱", "虚弱", "脆弱", "坏", "损坏",
    "有缺陷", "故障", "有瑕疵", "不完美", "丑", "怪诞", "讨厌", "恶心",
    "反感", "排斥", "冒犯", "粗俗", "粗鲁", "不礼貌", "不尊重", "侮辱",
    "恨", "鄙视", "憎恨", "厌恶", "痛恨", "破", "废品", "废物", "愚蠢",
    "笨", "白痴", "傻", "荒谬", "荒唐", "胡说", "疯狂", "疯", "笨拙",
    "尴尬", "不舒服", "痛苦", "伤害", "受苦", "折磨", "噩梦", "地狱",
    "悲伤", "抑郁", "阴郁", "黑暗", "凄凉", "严峻", "严厉", "残酷",
    "野蛮", "暴力", "血腥", "吓人", "诡异", "阴森", "怪异", "奇怪",
    "古怪", "离奇", "不安", "令人不安", "令人担忧", "惊人", "震惊",
    "骇人听闻", "离谱", "丑闻", "可耻", "无耻", "羞辱", "贬低", "错误",
    "不正确", "虚假", "假", "骗子", "作弊", "撒谎", "说谎", "谎",
    "不诚实", "不公平", "不公正", "有偏见", "歧视", "无知", "没文化",
    "不合逻辑", "不理性", "不合理", "空", "空洞", "空白", "荒芜", "无效",
    "琐碎", "微不足道", "无关", "不重要", "可忽略", "俗气", "便宜", "俗套",
    "花哨", "未加工", "未打磨", "未完成", "不完整", "部分", "有限", "受限",
    "窄", "紧", "拥挤", "乱", "脏", "污秽", "油腻", "黏", "过期", "死",
    "无生气", "平淡", "无味", "难吃", "水", "稀", "煮过头", "没熟", "烧焦",
    "湿软", "糊", "油", "肥", "重", "腻", "吐", "晕", "昏", "累", "疲劳",
    "困", "懒", "闲", "被动", "冷漠", "无所谓", "无情", "冷", "残忍",
    "刻薄", "恶毒", "恶意", "报复", "苦涩", "嫉妒", "贪婪", "自私", "自大",
    "骄傲", "自负", "虚荣", "自夸", "傲慢", "得意", "势利", "居高临下",
    "霸道", "控制", "操纵", "欺骗", "狡猾", "狡诈", "阴谋", "背叛", "不忠",
    "两面", "虚伪", "不真诚", "做作", "不自然", "僵硬", "木讷", "机械",
    "单调", "干燥", "无灵感", "无想象力", "无原创", "抄袭", "山寨", "剽窃",
    "偷", "复制", "模仿", "讽刺", "夸张", "过度", "表演过度", "浮夸", "狗血",
    "煽情", "矫情", "甜腻", "避雷", "雷", "大雷", "天雷", "踩雷", "踩雷了",
    "避雷了", "避雷警告", "劝退", "劝退了", "直接劝退", "劝退大片", "烂片",
    "大烂片", "烂剧", "烂尾", "烂尾剧", "烂尾了", "高开低走", "虎头蛇尾",
    "结局烂", "烂结局", "下头", "好下头", "太下头了", "下头男", "下头女",
    "下头行为", "尴尬癌", "尴尬到抠脚", "脚趾抠地", "社死", "大无语",
    "无语", "无语了", "无语子", "真无语", "无语死了", "服了", "我服了",
    "真服了", "服了服了", "吐了", "我要吐了", "看吐了", "看吐", "恶心到吐",
    "反胃", "辣眼睛", "辣眼", "太辣眼睛了", "辣鸡", "辣鸡剧", "垃圾剧",
    "垃圾片", "答辩", "依托答辩", "一坨答辩", "大便", "依托", "啥玩意",
    "什么玩意", "啥东西", "浪费时间", "浪费生命", "浪费我时间", "浪费表情",
    "白瞎", "白瞎了", "白看了", "白追了", "白花钱", "退钱", "退钱吧",
    "还我钱", "还我时间", "后悔看", "后悔看了", "后悔追了", "后悔点开",
    "不该看", "不该追", "看不下去", "看不下去啊", "真看不下去", "弃剧",
    "弃了", "弃剧了", "追不下去", "追不动", "追不下去了", "弃了弃了",
    "已弃剧", "已弃", "快进", "开倍速", "二倍速", "三倍速", "倍速看完",
    "快进看完", "看睡着了", "睡过去了", "安眠药", "催眠神剧", "催眠神片",
    "催眠", "催眠大片", "催眠神作", "好无聊", "太无聊", "太无聊了",
    "无聊死了", "无聊透顶", "无聊到爆", "无聊至极", "闷", "好闷", "闷死了",
    "沉闷", "枯燥无味", "老掉牙", "老土", "土味", "俗", "俗不可耐",
    "狗血剧", "狗血淋头", "太狗血", "离谱到家", "离谱到家了", "什么鬼",
    "搞什么鬼", "什么破玩意", "破剧", "破片", "烂到爆", "烂到极点",
    "烂到家", "烂透了", "烂死了", "烂爆", "垃圾玩意", "垃圾东西",
    "垃圾电影", "垃圾电视剧", "垃圾演技", "演技差", "演技尴尬", "演技烂",
    "演技拉胯", "拉胯", "拉跨", "太拉胯了", "拉胯到爆", "什么演技",
    "没演技", "毫无演技", "剧情烂", "剧情拉胯", "剧情尴尬", "剧情老套",
    "剧情无聊", "剧情拖沓", "节奏慢", "节奏拖沓", "节奏太慢", "节奏稀碎",
    "稀碎", "一塌糊涂", "乱七八糟", "乱糟糟", "槽点太多", "槽点满满",
    "槽点无数", "尴尬癌犯了", "抠出三室一厅", "三室一厅", "抠脚",
    "脚趾扣地", "脚趾抠出三室一厅", "烂梗", "老梗", "烂俗", "低俗", "三俗",
    "媚俗", "烂片之王", "年度最烂", "年度烂片", "史上最烂", "最烂没有之一",
    "毁原著", "毁经典", "魔改", "瞎改", "瞎编", "胡编乱造", "扯淡", "扯",
    "瞎扯", "胡说八道", "不知所云", "看不懂", "没看懂", "看不明白",
    "什么逻辑", "逻辑混乱", "没逻辑", "被恶心到了", "恶心人", "恶心到家",
    "生理不适", "不适", "引起不适", "令人不适", "不适感", "难受", "好难受",
    "看得难受", "憋屈", "看得憋屈", "憋屈死了", "气死", "气死了",
    "看得气死", "血压高", "血压飙升", "血压拉满", "生气", "看得生气",
    "好生气", "火大", "看得火大", "恼火", "看不懂剧情", "剧情莫名其妙",
    "莫名其妙", "莫名其妙结局", "家人们谁懂啊", "谁懂啊", "我真的会谢",
    "会谢", "谢了", "栓Q", "栓q", "thank you", "我真的栓Q", "服了你了",
    "真是服了", "大冤种", "冤种", "我是大冤种", "别看了", "千万别看",
    "建议别看", "不要看", "别看", "劝你别看", "看了后悔", "看完后悔",
    "后悔系列", "拔草", "拔草了", "不推荐系列", "小众但不推荐", "小众烂片",
    "小众雷", "被吹爆", "吹过头", "吹太过了", "名过其实", "过誉", "被高估",
    "高估", "高估了", "太被高估", "不咋地", "不怎么样", "一般般", "就那样",
    "拉完了", "答辩现场", "惨不忍睹", "毫无亮点", "毫无新意", "毫无诚意",
    "毫无逻辑", "毫无意义", "烂得离谱", "烂出天际", "史上最差", "难看到爆",
    "难看死了", "什么垃圾", "真垃圾", "太垃圾了", "垃圾中的垃圾", "极差体验"
]

# auto generate ~30k entries
# why: bigger coverage so new inputs still match some lexicon entries
POS_MODIFIERS = [
    "very", "really", "super", "extremely", "totally", "absolutely", "truly",
    "quite", "pretty", "so", "incredibly", "amazingly", "surprisingly",
    "genuinely", "honestly", "seriously", "definitely", "literally", "actually",
    "especially", "particularly", "highly", "deeply", "strongly", "completely",
    "utterly", "purely", "clearly", "kinda", "sorta", "real", "damn", "freaking"
]

NEG_MODIFIERS = [
    "not", "never", "no", "hardly", "barely", "scarcely", "rarely", "seldom",
    "not very", "not really", "not so", "kinda not", "sorta not", "definitely not",
    "absolutely not", "totally not", "not at all", "far from", "anything but",
    "nowhere near", "no way", "nope", "aint", "isnt", "wasnt", "didnt", "dont"
]

CN_POS_PREFIX = ["很", "非常", "超级", "特别", "真的", "太", "好", "超", "巨", "贼", "蛮", "挺"]
CN_NEG_PREFIX = ["不", "没", "别", "太不", "很不", "非常不", "一点都不", "完全不", "根本不", "不太", "不是很"]

POSITIVE_EN_GEN = set()
for m in POS_MODIFIERS:
    for w in list(POSITIVE_EN)[:250]:
        POSITIVE_EN_GEN.add(f"{m} {w}")
        POSITIVE_EN_GEN.add(f"{w} {m}")

NEGATIVE_EN_GEN = set()
for m in NEG_MODIFIERS:
    for w in list(NEGATIVE_EN)[:250]:
        NEGATIVE_EN_GEN.add(f"{m} {w}")

POSITIVE_CN_GEN = set()
for p in CN_POS_PREFIX:
    for w in POSITIVE_CN_WORDS[:300]:
        POSITIVE_CN_GEN.add(f"{p}{w}")

NEGATIVE_CN_GEN = set()
for p in CN_NEG_PREFIX:
    for w in NEGATIVE_CN_WORDS[:300]:
        NEGATIVE_CN_GEN.add(f"{p}{w}")

ALL_POSITIVE_EN = set(w.lower() for w in POSITIVE_EN) | set(w.lower() for w in POSITIVE_EN_SLANG) | set(w.lower() for w in POSITIVE_EN_GEN)
ALL_NEGATIVE_EN = set(w.lower() for w in NEGATIVE_EN) | set(w.lower() for w in NEGATIVE_EN_SLANG) | set(w.lower() for w in NEGATIVE_EN_GEN)

CN_ALL = {}
for w in POSITIVE_CN_WORDS:
    CN_ALL[w] = "good"
for w in NEGATIVE_CN_WORDS:
    CN_ALL[w] = "bad"
for w in POSITIVE_CN_GEN:
    CN_ALL[w] = "good"
for w in NEGATIVE_CN_GEN:
    CN_ALL[w] = "bad"

# print total when run directly so the size can be checked
if __name__ == "__main__":
    print("POSITIVE EN unique  :", len(ALL_POSITIVE_EN))
    print("NEGATIVE EN unique  :", len(ALL_NEGATIVE_EN))
    print("CHINESE entries     :", len(CN_ALL))
    print("TOTAL unique entries:", len(ALL_POSITIVE_EN) + len(ALL_NEGATIVE_EN) + len(CN_ALL))