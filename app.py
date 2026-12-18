"""Локальный анализ CSV с предсказаниями, без доступа к модели или S3."""
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt


def read_predictions(file, column):
    # Не скрываем ошибки данных: пользователь видит причину отказа.
    frame = pd.read_csv(file)
    if column not in frame:
        raise ValueError(f'Нет столбца {column!r}')
    values = pd.to_numeric(frame[column], errors='coerce')
    if values.empty or not np.isfinite(values.to_numpy(dtype=float)).all():
        raise ValueError('Нужны непустые конечные числовые предсказания')
    return values


def main():
    st.set_page_config(page_title='Airbnb: анализ предсказаний', layout='wide')
    st.title('Airbnb: анализ предсказаний')
    st.caption('Сравнение распределений прогнозов; без истинных цен нельзя оценить качество модели.')
    column = st.text_input('Столбец с прогнозом', 'prediction')
    baseline = st.file_uploader('Базовая выборка', type='csv', key='base')
    current = st.file_uploader('Новая выборка', type='csv', key='new')
    if baseline is None:
        st.info('Загрузите базовый CSV; для сравнения добавьте новый CSV.')
        return
    try:
        samples = {'Базовая': read_predictions(baseline, column)}
        if current is not None:
            samples['Новая'] = read_predictions(current, column)
    except (ValueError, pd.errors.ParserError, UnicodeError) as exc:
        st.error(str(exc))
        return
    stats = pd.DataFrame({name: values.describe() for name, values in samples.items()}).T
    st.dataframe(stats)
    for name, values in samples.items():
        st.metric(f'{name}: число объектов', len(values))
    # Общие границы интервалов и нормировка позволяют сравнивать разные объёмы выборок.
    bins = np.histogram_bin_edges(np.concatenate([v.to_numpy() for v in samples.values()]), bins=25)
    fig, ax = plt.subplots()
    for name, values in samples.items():
        ax.hist(values, bins=bins, density=True, alpha=.45, label=name)
    ax.set(xlabel='Предсказанная цена', ylabel='Плотность'); ax.legend()
    st.pyplot(fig); plt.close(fig)
    # Boxplot показывает медиану, квартили и выбросы.
    fig, ax = plt.subplots()
    ax.boxplot(list(samples.values()))
    ax.set_xticks(range(1, len(samples)+1), list(samples)); ax.set_ylabel('Предсказанная цена')
    st.pyplot(fig); plt.close(fig)
    if current is not None:
        st.write('Разница средних (новая − базовая):', float(samples['Новая'].mean()-samples['Базовая'].mean()))


if __name__ == '__main__':
    main()
