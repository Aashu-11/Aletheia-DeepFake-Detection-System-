"""Arabic for the sentences Aletheia itself writes. Evidence text and people's notes are never passed through here."""
import re
from copy import deepcopy

CHECKS = {"en": {"metadata": "File details", "voice": "Synthetic voice", "face": "Face manipulation", "synthetic": "Generated image", "transcript": "Transcript", "ocr": "Text in image", "text": "Message details"},
          "ar": {"metadata": "تفاصيل الملف", "voice": "صوت اصطناعي", "face": "تلاعب بالوجه", "synthetic": "صورة مولّدة", "transcript": "تفريغ الكلام", "ocr": "النص في الصورة", "text": "تفاصيل الرسالة"}}

ACTIONS = {"en": {"case.created": "Opened the case", "case.member_added": "Added a team member", "case.outcome": "Recorded the overall opinion", "evidence.received": "Added a file", "evidence.rejected": "Tried to add a file that was refused", "evidence.downloaded": "Downloaded an original", "evidence.verified": "Compared a file with its fingerprint", "run.finished": "Check finished", "run.failed": "Check failed", "run.requested": "Asked for a check to run again", "run.cancelled": "Cancelled a check", "run.requeued": "Check restarted after a worker stopped", "review.recorded": "Recorded a decision", "assistant.asked": "Asked the assistant", "report.drafted": "Prepared a draft report", "report.released": "Released the report", "report.opened": "Opened a report"},
           "ar": {"case.created": "فتح القضية", "case.member_added": "أضاف عضواً", "case.outcome": "سجل الرأي العام", "evidence.received": "أضاف ملفاً", "evidence.rejected": "حاول إضافة ملف رُفض", "evidence.downloaded": "نزّل ملفاً أصلياً", "evidence.verified": "قارن ملفاً ببصمته", "run.finished": "انتهى فحص", "run.failed": "فشل فحص", "run.requested": "طلب إعادة فحص", "run.cancelled": "ألغى فحصاً", "run.requeued": "أُعيد تشغيل فحص بعد توقف", "review.recorded": "سجل قراراً", "assistant.asked": "سأل المساعد", "report.drafted": "أعد مسودة تقرير", "report.released": "اعتمد التقرير", "report.opened": "فتح تقريراً"}}

EXACT = {
    "The face shows signs of manipulation.": "يُظهر الوجه مؤشرات تلاعب.",
    "No signs of face manipulation were found. This does not establish that the image is genuine.": "لم يُعثر على مؤشرات تلاعب بالوجه. وهذا لا يثبت أن الصورة أصلية.",
    "No signs of face manipulation were found. This does not establish that the video is genuine.": "لم يُعثر على مؤشرات تلاعب بالوجه. وهذا لا يثبت أن المقطع أصلي.",
    "This check cannot support a conclusion about the faces in this image.": "لا يمكن لهذا الفحص أن يدعم استنتاجاً بشأن الوجوه في هذه الصورة.",
    "This check cannot support a conclusion about the faces in this video.": "لا يمكن لهذا الفحص أن يدعم استنتاجاً بشأن الوجوه في هذا المقطع.",
    "Examines faces only. Backgrounds, bodies, text and sound are not covered.": "يفحص الوجوه فقط، ولا يشمل الخلفيات والأجسام والنصوص والصوت.",
    "Trained mainly on face swaps and re-enactment. Newer full-video generators may pass unnoticed.": "دُرّب أساساً على تبديل الوجوه وتحريكها. وقد لا يكتشف مقاطع مولّدة بالكامل بأدوات أحدث.",
    "The decision points for this check were measured on video, not on single pictures.": "قيست نقاط القرار لهذا الفحص على مقاطع فيديو، وليس على صور منفردة.",
    "Heavy compression, motion blur, side-on faces and beauty filters can raise or lower the score.": "قد يرفع الدرجة أو يخفضها الضغط الشديد وضبابية الحركة والوجوه الجانبية ومرشحات التجميل.",
    "Raw model output. Higher is more like a manipulated face. It is not a probability.": "مخرج خام للنموذج. كلما ارتفع كان أقرب إلى وجه متلاعب به، وليس احتمالاً.",
    "Face-manipulation margin": "درجة التلاعب بالوجه",
    "Face-manipulation margin, mean over samples": "درجة التلاعب بالوجه، متوسط العينات",
    "1 face": "وجه واحد",
    "The file's own records point to generative AI or to a change after signing. See the marked fields.": "تشير سجلات الملف نفسه إلى ذكاء اصطناعي توليدي أو إلى تغيير بعد التوقيع. راجع الحقول المحددة.",
    "No notable embedded fields. This is normal for files sent through messaging apps.": "لا توجد حقول مضمّنة لافتة. وهذا طبيعي في الملفات المرسلة عبر تطبيقات المراسلة.",
    "Container, embedded tags and Content Credentials": "حاوية الملف والوسوم المضمّنة وبيانات اعتماد المحتوى",
    "Metadata can be edited or removed, and most messaging apps strip it. Missing metadata is normal.": "يمكن تعديل البيانات الوصفية أو حذفها، ومعظم تطبيقات المراسلة تزيلها. وغيابها أمر طبيعي.",
    "Dates come from the device that wrote them and may be wrong.": "التواريخ مصدرها الجهاز الذي كتبها وقد تكون خاطئة.",
    "Names a generative AI tool": "يذكر أداة ذكاء اصطناعي توليدي",
    "Names editing or export software": "يذكر برنامج تحرير أو تصدير",
    "Recorded date": "التاريخ المسجل",
    "Device or system": "الجهاز أو النظام",
    "Recorded location": "الموقع المسجل",
    "Content Credentials do not match the file": "بيانات اعتماد المحتوى لا تطابق الملف",
    "Content Credentials declare AI generation": "بيانات اعتماد المحتوى تصرّح بتوليد بالذكاء الاصطناعي",
    "Content Credentials present": "بيانات اعتماد المحتوى موجودة",
    "The file changed after it was signed": "تغيّر الملف بعد توقيعه",
    "an unnamed tool": "أداة غير مسماة",
    "No readable text was found in this image.": "لم يُعثر على نص مقروء في هذه الصورة.",
    "Machine-read text. Check every name, amount and account number against the image.": "نص قُرئ آلياً. طابق كل اسم ومبلغ ورقم حساب مع الصورة.",
    "Reading the text on a receipt does not show that the payment happened. Only the bank can confirm that.": "قراءة نص الإيصال لا تدل على أن الدفع قد تم. البنك وحده يستطيع تأكيد ذلك.",
    "This looks like a screenshot, document or drawing. The check only works on photographs, so it was not run.": "تبدو هذه لقطة شاشة أو مستنداً أو رسماً. يعمل هذا الفحص على الصور الفوتوغرافية فقط، لذلك لم يُنفذ.",
    "The result changed when the image was resized and re-compressed the way messaging apps do, so it is reported as inconclusive.": "تغيّرت النتيجة عند تصغير الصورة وإعادة ضغطها كما تفعل تطبيقات المراسلة، لذلك سُجلت غير حاسمة.",
    "The picture shows signs of having been made by an image generator.": "تُظهر الصورة مؤشرات على أنها من إنتاج مولّد صور.",
    "No signs of an image generator were found. This does not establish that the picture is genuine.": "لم يُعثر على مؤشرات لمولّد صور. وهذا لا يثبت أن الصورة أصلية.",
    "This check cannot support a conclusion about how the picture was made.": "لا يمكن لهذا الفحص أن يدعم استنتاجاً بشأن طريقة إنتاج الصورة.",
    "The central square of the whole image": "المربع الأوسط من الصورة الكاملة",
    "Generated-image score": "درجة الصورة المولّدة",
    "Raw model output. Higher is more like a generated image. It is not a probability.": "مخرج خام للنموذج. كلما ارتفع كان أقرب إلى صورة مولّدة، وليس احتمالاً.",
    "Judges the whole picture. It cannot find a small edited area in a real photo.": "يحكم على الصورة كاملة، ولا يستطيع إيجاد جزء صغير معدّل في صورة حقيقية.",
    "Screenshots, drawings, strong filters and very small images are outside what it does well.": "لا يُعتمد عليه مع لقطات الشاشة والرسوم والمرشحات القوية والصور الصغيرة جداً.",
    "New image generators may leave traces the model has not learned.": "قد تترك مولّدات الصور الجديدة آثاراً لم يتعلمها النموذج.",
    "Whole image": "الصورة كاملة",
    "Found by fixed rules in Arabic and English. Unusual spellings and other languages can be missed.": "استُخرجت بقواعد ثابتة بالعربية والإنجليزية. وقد تفوتها الكتابات غير المألوفة واللغات الأخرى.",
    "Aletheia does not judge whether a message was written by AI. No reliable test exists for short messages.": "لا يحكم أليثيا على ما إذا كانت الرسالة مكتوبة بالذكاء الاصطناعي، إذ لا يوجد اختبار موثوق للرسائل القصيرة.",
    "No speech was recognised in this recording.": "لم يُتعرف على كلام في هذا التسجيل.",
    "Record the overall opinion.": "سجّل الرأي العام.",
    "The language could not be identified with confidence.": "تعذر تحديد اللغة بثقة.",
    "The speech was not recognised as Arabic or English, so this transcript may be wrong.": "لم يُتعرَّف على الكلام بوصفه عربياً أو إنجليزياً، لذا قد يكون هذا النص خاطئاً.",
    "A machine transcript. Names, numbers and account details must be checked against the recording.": "تفريغ آلي. يجب مطابقة الأسماء والأرقام وبيانات الحسابات مع التسجيل.",
    "Speakers are not separated or identified.": "لا يُفصل بين المتحدثين ولا تُحدد هوياتهم.",
    "The recording is silent, so there is no voice to examine.": "التسجيل صامت، فلا يوجد صوت لفحصه.",
    "The result changed when the audio was re-compressed the way messaging apps do, so it is reported as inconclusive.": "تغيّرت النتيجة عند إعادة ضغط الصوت كما تفعل تطبيقات المراسلة، لذلك سُجلت غير حاسمة.",
    "This is a very short recording. Short clips give less reliable results.": "هذا تسجيل قصير جداً. والمقاطع القصيرة تعطي نتائج أقل موثوقية.",
    "No traces of synthetic speech were found. This does not establish that the voice is genuine.": "لم يُعثر على آثار لكلام اصطناعي. وهذا لا يثبت أن الصوت أصلي.",
    "This check cannot support a conclusion about the voice in this recording.": "لا يمكن لهذا الفحص أن يدعم استنتاجاً بشأن الصوت في هذا التسجيل.",
    "Synthetic-speech score, median window": "درجة الكلام الاصطناعي، النافذة الوسطى",
    "Two model outputs combined with fixed weights. Higher is more like synthetic speech. It is not a probability.": "مخرجا نموذجين مجموعان بأوزان ثابتة. كلما ارتفعت الدرجة كانت أقرب إلى كلام اصطناعي، وليست احتمالاً.",
    "Looks for traces of speech synthesis and voice conversion. It cannot say who is speaking.": "يبحث عن آثار توليد الكلام وتحويل الصوت، ولا يستطيع تحديد هوية المتحدث.",
    "Noise, music, overlapping speakers and repeated forwarding can hide traces or create false ones.": "قد تخفي الضوضاء والموسيقى وتداخل المتحدثين وتكرار إعادة التوجيه الآثار أو تُنشئ آثاراً خاطئة.",
    "A cloned voice from a tool the model has not seen may pass unnoticed.": "قد لا يُكتشف صوت مستنسخ بأداة لم يتعلمها النموذج.",
    "Whole recording": "التسجيل كاملاً",
    "The files mention different amounts. This may matter or may refer to different payments.": "تذكر الملفات مبالغ مختلفة. قد يكون ذلك مهماً وقد يتعلق بمدفوعات مختلفة.",
    "It was misread, mistyped or is not a real account number.": "إما أنه قُرئ أو كُتب خطأً أو أنه ليس رقم حساب حقيقياً.",
    "Their hashes are identical.": "بصماتها متطابقة.",
    "Add at least one file.": "أضف ملفاً واحداً على الأقل.",
    "The analysis worker stopped twice while running this check.": "توقف برنامج التحليل مرتين أثناء تنفيذ هذا الفحص.",
    "The graphics card ran out of memory.": "نفدت ذاكرة بطاقة الرسوميات.",
    "The check stopped unexpectedly.": "توقف الفحص بشكل غير متوقع.",
    "The audio stream contains no samples.": "لا يحتوي المسار الصوتي على بيانات.",
    "The stored copy of this file has changed since it was first received.": "تغيّرت النسخة المحفوظة من هذا الملف منذ استلامه أول مرة.",
    "The original file is missing from the evidence store.": "الملف الأصلي مفقود من مخزن الأدلة.",
    "The original no longer matches its intake hash. It has been blocked from use.": "لم يعد الأصل مطابقاً لبصمة الاستلام، وقد مُنع استخدامه.",
    "The stored report no longer matches its recorded hash.": "لم يعد التقرير المحفوظ مطابقاً لبصمته المسجلة.",
    "The file is empty.": "الملف فارغ.",
    "The image is too large to process safely.": "الصورة أكبر من أن تُعالج بأمان.",
    "The image is damaged and cannot be opened.": "الصورة تالفة ولا يمكن فتحها.",
    "The file type was not recognised, or the file is damaged.": "لم يُتعرف على نوع الملف، أو أن الملف تالف.",
    "The file contains no audio or video.": "لا يحتوي الملف على صوت أو فيديو.",
    "Use at least 12 characters for the password.": "استخدم 12 حرفاً على الأقل لكلمة المرور.",
    "The username or password is not correct.": "اسم المستخدم أو كلمة المرور غير صحيحة.",
    "This account is locked for a few minutes after too many attempts.": "أُقفل هذا الحساب بضع دقائق بعد محاولات كثيرة.",
    "Sign in to continue.": "سجّل الدخول للمتابعة.",
    "This page is out of date. Reload it and try again.": "هذه الصفحة قديمة. أعد تحميلها وحاول مجدداً.",
    "Your role does not allow this.": "دورك لا يسمح بذلك.",
    "That case was not found, or you are not a member of it.": "لم يُعثر على القضية، أو أنك لست عضواً فيها.",
    "Unknown role.": "دور غير معروف.",
    "Enter a name, and a username made of letters, numbers, dots or dashes.": "أدخل اسماً، واسم مستخدم من أحرف لاتينية أو أرقام أو نقاط أو شرطات.",
    "That username is taken.": "اسم المستخدم مستعمل.",
    "Choose an active officer, examiner or supervisor.": "اختر ضابطاً أو فاحصاً أو مشرفاً نشطاً.",
    "That file was not found.": "لم يُعثر على الملف.",
    "That check does not apply to this file.": "لا ينطبق هذا الفحص على هذا الملف.",
    "That check is already running.": "هذا الفحص قيد التنفيذ بالفعل.",
    "That check was not found.": "لم يُعثر على الفحص.",
    "That check has already finished.": "انتهى هذا الفحص بالفعل.",
    "A newer run has replaced this one. Review that instead.": "حل محل هذا التشغيل تشغيل أحدث. راجع الأحدث.",
    "Wait for the check to finish.": "انتظر حتى ينتهي الفحص.",
    "Record a reason for a check with no result, or a decision for a check with one.": "سجّل سبباً لفحص بلا نتيجة، أو قراراً لفحص له نتيجة.",
    "Add a short note explaining the decision.": "أضف ملاحظة قصيرة تشرح القرار.",
    "That report was not found.": "لم يُعثر على التقرير.",
    "Only the newest draft can be released.": "يمكن اعتماد أحدث مسودة فقط.",
    "The person who prepared a report cannot release it. Ask another supervisor, or have a colleague prepare it.": "لا يمكن لمن أعد التقرير أن يعتمده. اطلب من مشرف آخر، أو كلّف زميلاً بإعداده.",
    "This report cannot be released yet.": "لا يمكن اعتماد هذا التقرير بعد.",
    "Not found.": "غير موجود.",
    "The web app has not been built. Run npm run build in the web folder.": "لم تُبنَ واجهة الويب. نفّذ npm run build في مجلد web.",
}

WORDING = {"urgency": "استعجال", "secrecy": "طلب سرية", "payment request": "طلب دفع", "new or changed number": "رقم جديد أو متغير", "code or password request": "طلب رمز أو كلمة مرور"}
KINDS = {"Amount": "المبلغ", "Bank account (IBAN)": "الحساب البنكي (IBAN)", "Bank account": "الحساب البنكي", "Phone number": "رقم الهاتف", "Email address": "البريد الإلكتروني", "Link": "الرابط",
         "Reference number": "الرقم المرجعي", "Date": "التاريخ", "Time": "الوقت", "Wording": "صياغة"}
_kinds = "|".join(re.escape(k) for k in sorted(KINDS, key=len, reverse=True))
_checks = "|".join(re.escape(c) for c in CHECKS["en"].values())
_CHECK_AR = {en: CHECKS["ar"][key] for key, en in CHECKS["en"].items()}


def _wording(text: str) -> str:
    return "، ".join(WORDING.get(w, w) for w in text.split(", "))


def _said(text: str) -> str:
    parts = re.findall(r"(E\d+(?: and E\d+)*) says? (.+?)(?=, E\d|$)", text)
    return "، و".join(f"{who.replace(' and ', ' و')}: {value}" for who, value in parts)


PATTERNS = [(re.compile(p + r"\Z", re.S), r) for p, r in [
    (r"No face of at least (\d+) pixels was found\.", r"لم يُعثر على وجه بعرض \1 بكسل على الأقل."),
    (r"No face of at least (\d+) pixels was found in (\d+) sampled frames\.", r"لم يُعثر على وجه بعرض \1 بكسل على الأقل في الإطارات المفحوصة وعددها \2."),
    (r"Face (\d+): the result changed after re-compression, so it is reported as inconclusive\.", r"الوجه \1: تغيّرت النتيجة بعد إعادة الضغط، لذلك سُجلت غير حاسمة."),
    (r"(\d+) of (\d+) faces show signs of manipulation\.", r"وجوه عليها مؤشرات تلاعب: \1 من \2."),
    (r"Faces? ([\d, and]+) shows? signs of manipulation\.", lambda m: f"مؤشرات تلاعب في الوجه {m[1].replace(' and ', ' و')}."),
    (r"This check cannot support a conclusion about face (.+)\.", r"لا يمكن لهذا الفحص أن يدعم استنتاجاً بشأن الوجه \1."),
    (r"This is a long video, so it was sampled ([\d.]+) times a second instead of (\d+)\.", r"المقطع طويل، لذلك أُخذت العينات بمعدل \1 في الثانية بدلاً من \2."),
    (r"Not examined because the face is too small or appears too briefly: face (.+)\.", r"لم يُفحص لأن الوجه صغير جداً أو يظهر لفترة قصيرة جداً: الوجه \1."),
    (r"Not examined because the face is too small: face (.+)\.", r"لم يُفحص لأن الوجه صغير جداً: الوجه \1."),
    (r"No face stays at least (\d+) pixels wide for (\d+) seconds, so this check could not run\.", r"لا يظهر أي وجه بعرض \1 بكسل على الأقل لمدة \2 ثانية، لذلك تعذر تنفيذ الفحص."),
    (r"No face is at least (\d+) pixels wide, so this check could not run\.", r"لا يوجد وجه بعرض \1 بكسل على الأقل، لذلك تعذر تنفيذ الفحص."),
    (r"(\d+) faces were found\. The first (\d+) were examined\.", r"عدد الوجوه المكتشفة \1، وفُحص أول \2 منها."),
    (r"(\d+) face samples from (\d+) frames, ([\d.]+) per second", r"عينات الوجوه: \1، من إطارات عددها \2، بمعدل \3 في الثانية"),
    (r"(\d+) sampled frames", r"عدد الإطارات المفحوصة: \1"),
    (r"(\d+) faces", r"عدد الوجوه: \1"),
    (r"Face (\d+) at (.+)", r"الوجه \1 عند \2"),
    (r"Face (\d+), (.+)", r"الوجه \1، \2"),
    (r"Face (\d+)", r"الوجه \1"),
    (r"(\d+) notable fields were recorded\.", r"عدد الحقول اللافتة المسجلة: \1."),
    (r"(\d+) of (\d+) text areas were hard to read\. Check them against the image\.", r"مواضع نص صعبة القراءة: \1 من \2. طابقها مع الصورة."),
    (r"(\d+) of (\d+) passages were hard to hear\. Check them first\.", r"مقاطع صعبة السماع: \1 من \2. راجعها أولاً."),
    (r"(\d+) text areas", r"مواضع النص: \1"),
    (r"The image is (\d+)×(\d+)\. The shorter side must be at least (\d+) pixels\.", r"أبعاد الصورة \1×\2. يجب ألا يقل الضلع الأقصر عن \3 بكسل."),
    (r"Only the first ([\d,]+) characters were read\.", r"قُرئ أول \1 حرف فقط."),
    (r"([\d,]+) characters", r"عدد الأحرف: \1"),
    (r"([\d.]+) s of sound", r"\1 ثانية من الصوت"),
    (r"The recording is ([\d.]+) s long\. At least (\d+) s is needed\.", r"مدة التسجيل \1 ثانية. يلزم \2 ثانية على الأقل."),
    (r"Traces of synthetic speech in (\d+) of (\d+) seconds\. Listen to the marked parts first\.", r"آثار كلام اصطناعي في \1 من \2 ثانية. استمع إلى الأجزاء المحددة أولاً."),
    (r"(\d+) overlapping windows of ([\d.]+) s across ([\d.]+) s of sound", r"نوافذ متداخلة عددها \1، مدة كل منها \2 ثانية، على امتداد \3 ثانية من الصوت"),
    (r"(\d+) details? to follow up; wording that shows (.+)\.", lambda m: f"تفاصيل للمتابعة: {m[1]}. صياغة تدل على: {_wording(m[2])}."),
    (r"(\d+) details? to follow up\.", r"تفاصيل للمتابعة: \1."),
    (r"No amounts, accounts or contacts; wording that shows (.+)\.", lambda m: f"لا توجد مبالغ أو حسابات أو جهات اتصال. صياغة تدل على: {_wording(m[1])}."),
    (r"No amounts, accounts or contacts\.", "لا توجد مبالغ أو حسابات أو جهات اتصال."),
    (rf"({_kinds}): (.+)", lambda m: f"{KINDS[m[1]]}: {WORDING.get(m[2].lower(), m[2])}"),
    (rf"({_kinds}) (.+) appears in (\d+) files", lambda m: f"{KINDS[m[1]]} {m[2]} يظهر في ملفات عددها {m[3]}"),
    (r"Found in (.+)\.", r"وُجد في \1."),
    (r"Account number in (E\d+) fails its checksum", r"رقم الحساب في \1 لا يجتاز رقم التحقق"),
    (r"(E\d+(?:, E\d+)+) are the same file", r"\1 هي الملف نفسه"),
    (r"E\d+(?: and E\d+)* says? .+", lambda m: _said(m[0])),
    (rf"(E\d+), ({_checks}): still being checked\.", lambda m: f"{m[1]}، {_CHECK_AR[m[2]]}: ما زال قيد الفحص."),
    (rf"(E\d+), ({_checks}): an examiner must review this result\.", lambda m: f"{m[1]}، {_CHECK_AR[m[2]]}: يجب أن يراجع فاحص هذه النتيجة."),
    (rf"(E\d+), ({_checks}): record why this check has no result\.", lambda m: f"{m[1]}، {_CHECK_AR[m[2]]}: سجّل سبب عدم وجود نتيجة لهذا الفحص."),
    (r"The check did not finish within (\d+) minutes and was stopped\.", r"لم ينته الفحص خلال \1 دقيقة فأُوقف."),
    (r"The check stopped unexpectedly \((.+)\)\.", r"توقف الفحص بشكل غير متوقع (\1)."),
    (r"The file could not be opened as audio or video: (.+)", r"تعذر فتح الملف كصوت أو فيديو: \1"),
    (r"The video stream could not be decoded: (.+)", r"تعذر فك ترميز مسار الفيديو: \1"),
    (r"The audio stream could not be decoded: (.+)", r"تعذر فك ترميز المسار الصوتي: \1"),
    (r"Files can be up to (\d+) MB\.", r"الحد الأقصى لحجم الملف \1 ميغابايت."),
    (r"This is (.+)\. Upload the audio, video, image or text files themselves\.", r"هذا الملف من نوع \1. ارفع ملفات الصوت أو الفيديو أو الصور أو النصوص نفسها."),
    (r"(.+) images are not supported\.", r"صور \1 غير مدعومة."),
    (r"Recordings can be up to (\d+) minutes\. Split longer files and upload the parts\.", r"الحد الأقصى للتسجيل \1 دقيقة. قسّم الملفات الأطول وارفع الأجزاء."),
    (r"Decision points chosen on (.+) labelled samples: at most (\d+%) of genuine samples in any set above the upper point, at most (\d+%) of fakes in any set below the lower one\. Scores between "
     r"the two points are inconclusive\. (Sets with no speaker or source names were split by file, so the same person may appear in both halves\.|"
     r"A face swap joins two people\. Samples were split by the first person named in the file, so the second may appear in both halves\.)",
     lambda m: f"اختيرت نقاط القرار على عينات مصنفة: {_sets(m[1])}. لا يتجاوز النقطة العليا أكثر من {m[2]} من العينات الأصلية في أي مجموعة، ولا يقل عن النقطة الدنيا أكثر من {m[3]} من العينات المزيفة في أي مجموعة. "
               "الدرجات بين النقطتين غير حاسمة. " + ("المجموعات التي لا تذكر المتحدث أو المصدر قُسمت حسب الملف، لذلك قد يظهر الشخص نفسه في النصفين." if m[4].startswith("Sets") else
               "يجمع تبديل الوجه بين شخصين. قُسمت العينات حسب الشخص الأول المذكور في اسم الملف، لذلك قد يظهر الشخص الثاني في النصفين.")),
]]


SETS = {"In-the-Wild, English": "In-the-Wild، بالإنجليزية", "ASVspoof 2021 DF, re-compressed": "ASVspoof 2021 DF، معاد الضغط", "ArAD, Arabic": "ArAD، بالعربية",
        "Photographs and generated images": "صور فوتوغرافية وصور مولدة", "Actor videos and face swaps": "مقاطع ممثلين وتبديل وجوه"}


def _sets(names: str) -> str:
    for english, translated in SETS.items():
        names = names.replace(english, translated)
    return names.replace("), ", ")، ")


def arabic(text):
    """Returns the Arabic for a sentence written by Aletheia, or the text unchanged if it is not one."""
    if not isinstance(text, str):
        return text
    if text in EXACT:
        return EXACT[text]
    for pattern, replacement in PATTERNS:
        match = pattern.match(text)
        if match:
            return replacement(match) if callable(replacement) else match.expand(replacement)
    return text


def rejected(text: str) -> str:
    """Upload errors start with the file name, which must stay as it is."""
    name, split, reason = text.rpartition(": ")
    return f"{name}: {arabic(reason)}" if split and arabic(text) == text else arabic(text)


def localise(case: dict) -> dict:
    """A copy of a case view with Aletheia's own sentences in Arabic."""
    case = deepcopy(case)
    for run in (r for item in case["evidence"] for r in item["runs"]):
        for key in ("summary", "error"):
            run[key] = arabic(run[key])
        result = run.get("result")
        if not result:
            continue
        for key in ("summary", "scope", "score_name", "score_meaning"):
            result[key] = arabic(result.get(key))
        for key in ("limitations", "warnings"):
            result[key] = [arabic(s) for s in result[key]]
        for ref in result["refs"]:
            ref["label"] = arabic(ref["label"])
        for fact in result["data"].get("facts", []):
            fact["label"] = arabic(fact["label"])
            if fact.get("ref") and fact["value"] in ("The file changed after it was signed", "an unnamed tool"):
                fact["value"] = arabic(fact["value"])
        if result.get("calibration"):
            result["calibration"]["basis"] = arabic(result["calibration"]["basis"])
    for fact in case["facts"]:
        fact["title"], fact["detail"] = arabic(fact["title"]), arabic(fact["detail"])
    for item in case.get("blockers", []):
        item["text"] = arabic(item["text"])
    return case
