import { useQuery } from '@tanstack/react-query'
import { Shell, useSmoothScroll } from '@/components/Shell'
import { Skeleton } from '@/components/ui/skeleton'
import { api, type Check, type System } from '@/lib/api'
import { CHECKS, useLang } from '@/lib/lang'

export default function Methods() {
  const { t, p, lang } = useLang()
  useSmoothScroll()
  const system = useQuery({ queryKey: ['system', lang], queryFn: () => api.get<System>('/system') })
  const s = system.data
  return (
    <Shell>
      <div className="mx-auto max-w-5xl px-4 py-10">
        <h1 className="text-2xl font-semibold">{t('How the checks work, and how well', 'كيف تعمل الفحوصات وما مدى دقتها')}</h1>
        <p className="mt-2 max-w-[70ch] text-soft">{t('The team measured these numbers on small labelled samples that were not used to set the decision points. The team chose the image model and paired the two voice models after seeing results on all of these samples. It also changed two rules of the face check after one test clip was wrongly flagged. Real use will probably do worse. They do not show how the checks will do on real cases, and this is not a forensic validation.', 'قاس الفريق هذه الأرقام على عينات صغيرة مصنفة لم تُستخدم في تحديد نقاط القرار. وقد اختار الفريق نموذج الصور وجمع نموذجي الصوت بعد رؤية النتائج على هذه العينات كلها. وغيّر الفريق أيضاً قاعدتين في فحص الوجه بعد ظهور مؤشرات خاطئة على مقطع أصلي واحد. لذلك يُرجح أن يكون الأداء الفعلي أقل. وهي لا تبين أداء الفحوصات في القضايا الحقيقية، وليست اعتماداً جنائياً.')}</p>
        {!s ? <Skeleton className="mt-8 h-72" /> : (
          <>
            {Object.entries(s.calibration).map(([check, c]) => (
              <section key={check} className="mt-10">
                <h2 className="text-xl font-semibold">{p(CHECKS[check as Check])}</h2>
                <p className="mt-1 max-w-[75ch] text-sm text-soft">{c.basis}</p>
                <div className="mt-4 overflow-x-auto rounded-xl border bg-panel" data-lenis-prevent-horizontal>
                  <table className="w-full min-w-3xl text-sm">
                    <thead className="bg-sunken text-start text-soft"><tr>{[t('Sample', 'العينة'), t('Genuine', 'أصلي'), t('Fake', 'مزيف'), t('Fakes with signals', 'مزيف ظهرت عليه مؤشرات'), t('Fakes missed', 'مزيف لم يُكتشف'), t('Genuine with signals', 'أصلي ظهرت عليه مؤشرات'), t('Inconclusive', 'غير حاسم'), t('Not examined', 'لم يُفحص'), 'AUC'].map((h) => <th key={h} scope="col" className="px-3 py-2 text-start font-medium">{h}</th>)}</tr></thead>
                    <tbody className="divide-y divide-line">{c.held_out?.map((r) => <tr key={r.set}><th scope="row" className="px-3 py-2 text-start font-medium">{r.set}</th><td className="px-3">{r.genuine}</td><td className="px-3">{r.fake}</td><td className="px-3">{r.caught}</td><td className="px-3">{r.missed}</td><td className="px-3">{r.false_alarms}</td><td className="px-3">{r.undecided}</td><td className="px-3">{r.not_examined}</td><td className="px-3">{r.auc.toFixed(3)}</td></tr>)}</tbody>
                  </table>
                </div>
              </section>
            ))}
            <h2 className="mt-12 text-xl font-semibold">{t('Models on this machine', 'النماذج على هذا الجهاز')}</h2>
            <ul className="mt-4 divide-y divide-line rounded-xl border bg-panel">
              {s.models.map((m) => <li key={m.key} className="grid gap-1 px-4 py-4"><div className="flex flex-wrap items-baseline justify-between gap-2"><p className="font-medium"><bdi>{m.name}</bdi></p><p className="text-sm text-soft">{m.licence}{!m.installed && <span className="ms-2 text-destructive">{t('Not installed', 'غير مثبت')}</span>}</p></div><p className="text-sm text-soft" dir="ltr">{m.source}</p><p className="max-w-[80ch] text-sm" dir="auto">{m.trained_on}</p></li>)}
              <li className="px-4 py-4"><p className="font-medium">{t('Assistant', 'المساعد')}</p><p className="text-sm">{s.assistant.available ? t(`${s.assistant.model}, running on this machine.`, `${s.assistant.model}، يعمل على هذا الجهاز.`) : t('No language model is running. The assistant answers directly from recorded results.', 'لا يوجد نموذج لغوي قيد التشغيل. يجيب المساعد مباشرة من النتائج المسجلة.')}</p></li>
            </ul>
          </>
        )}
      </div>
    </Shell>
  )
}
