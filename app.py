import pandas as pd
import joblib
# استيراد jsonify الجديدة للرد على طلبات AJAX
from flask import Flask, render_template, request, jsonify 
import numpy as np
import sys

# تهيئة تطبيق Flask
app = Flask(__name__)

# المسار إلى ملف النموذج
MODEL_PATH = 'cancer_prediction_model.pkl'

# تحميل النموذج المُدرب عند بدء تشغيل التطبيق
try:
    model_pipeline = joblib.load(MODEL_PATH)
    print("✅ تم تحميل النموذج بنجاح.")
except FileNotFoundError:
    print(f"❌ لم يتم العثور على ملف النموذج: {MODEL_PATH}")
    # لن نوقف التطبيق لكن سنضع مؤشر للخطأ
    model_pipeline = None 
except Exception as e:
    print(f"❌ حدث خطأ أثناء تحميل النموذج: {e}", file=sys.stderr)
    model_pipeline = None
    
# قائمة أسماء الأعمدة المستخدمة للتدريب
FEATURE_NAMES = [
    "Clump_Thickness", "Uniformity_of_Cell_Size",
    "Uniformity_of_Cell_Shape", "Marginal_Adhesion", "Single_Epithelial_Cell_Size",
    "Bare_Nuclei", "Bland_Chromatin", "Normal_Nucleoli", "Mitoses",
]

# المسار الرئيسي (لعرض الواجهة الترحيبية)
@app.route('/')
def welcome():
    """يعرض صفحة الترحيب."""
    # يجب أن يكون ملف 'welcome.html' داخل مجلد 'templates'
    return render_template('welcome.html')

# المسار الخاص بنموذج التنبؤ (يستقبل GET لعرض النموذج و POST لإجراء التنبؤ)
@app.route('/analysis', methods=['GET', 'POST'])
def analysis():
    """
    إذا كانت الطريقة GET: يعرض صفحة نموذج إدخال البيانات (index.html).
    إذا كانت الطريقة POST: يستقبل البيانات ويُجري التنبؤ ويرد بصيغة JSON.
    """
    
    # ------------------ (GET) عرض النموذج ------------------
    if request.method == 'GET':
        # يعرض نموذج الإدخال لأول مرة
        # يتم استخدام index.html الذي تم تعديله ليستخدم AJAX
        return render_template('index.html')

    # ------------------ (POST) إجراء التنبؤ ------------------
    elif request.method == 'POST':
        # التحقق من تحميل النموذج أولاً
        if model_pipeline is None:
            # الرد بصيغة JSON مع رسالة خطأ وحالة HTTP 500
            return jsonify({'prediction_text': "خطأ: لم يتم تحميل نموذج التنبؤ على الخادم."}), 500
        
        try:
            # (1) جمع البيانات من النموذج
            data = request.form.to_dict()
            
            # (2) تحويل البيانات والتحقق من صلاحيتها
            input_data = []
            for col in FEATURE_NAMES:
                value = data.get(col)
                if value is None or not value.isdigit():
                    raise ValueError(f"قيمة غير صالحة أو مفقودة لـ: {col}")
                
                num_value = int(value)
                if not (1 <= num_value <= 10):
                    raise ValueError(f"يجب أن تكون قيمة {col} بين 1 و 10.")
                
                input_data.append(num_value)

            df_input = pd.DataFrame([input_data], columns=FEATURE_NAMES)
            
            # (3) إجراء التنبؤ
            prediction = model_pipeline.predict(df_input)[0]
            
            # (4) تفسير النتيجة
            if prediction == 1:
                message = "⚠️ بناءً على البيانات، هناك احتمال كبير بأن تكون الخلايا خبيثة. يرجى مراجعة طبيب مختص."
            else:
                message = "✅ بناءً على البيانات، الخلايا تبدو حميدة."
            
            # (5) إرجاع النتيجة بصيغة JSON
            return jsonify({'prediction_text': message})

        except ValueError as ve:
            # خطأ في التحقق من صحة البيانات (400 Bad Request)
            error_message = f"خطأ في الإدخال: {ve}"
            print(error_message)
            return jsonify({'prediction_text': error_message}), 400
            
        except Exception as e:
            # خطأ عام أثناء التنبؤ (500 Internal Server Error)
            error_message = f"حدث خطأ غير متوقع أثناء التنبؤ: {e}"
            print(error_message)
            return jsonify({'prediction_text': "حدث خطأ غير متوقع. يرجى مراجعة سجلات الخادم."}), 500


if __name__ == "__main__":
    # تشغيل التطبيق على المنفذ 5000 (افتراضي)
    app.run(debug=True)