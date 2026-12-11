"""
Starter for demonstration of laboratory work.
"""

# pylint: disable=too-many-locals, undefined-variable, unused-import
import json

from admin_utils.constants import DEVICE, GLOBAL_BATCH_SIZE_TEST, GLOBAL_MAX_LENGTH
from core_utils.llm.time_decorator import report_time

# from pathlib import Path
from lab_7_llm.main import LLMPipeline, RawDataImporter, RawDataPreprocessor, TaskDataset


@report_time
def main() -> None:
    """
    Run the translation pipeline.
    """
    try:
        with open('lab_7_llm/settings.json', 'r', encoding='utf-8') as file:
            settings = json.load(file)
    except FileNotFoundError:
        with open('settings.json', 'r', encoding='utf-8') as file:
            settings = json.load(file)

    importer = RawDataImporter(settings['parameters']['dataset'])
    importer.obtain()

    if importer.raw_data is None:
        raise ValueError("Dataset is not properly loaded")

    preprocessor = RawDataPreprocessor(importer.raw_data)
    preprocessor.transform()

    batch_size = GLOBAL_BATCH_SIZE_TEST
    max_length = GLOBAL_MAX_LENGTH
    device = DEVICE

    if preprocessor.data is None:
        raise ValueError("Dataset is not properly loaded")

    dataset = TaskDataset(preprocessor.data)

    pipeline = LLMPipeline(settings['parameters']['model'], dataset, max_length, batch_size, device)

    sample = dataset[0]
    result = pipeline.infer_sample(sample)
    print(f"Sample prediction: {result}")

    '''
    ds_inferred = pipeline.infer_dataset()

    output_dir = Path("dist")
    output_dir.mkdir(parents=True, exist_ok=True)

    ds_inferred.to_csv(
        output_dir / "predictions.csv",
        index=False
    )'''

    assert result is not None, "Demo does not work correctly"


if __name__ == "__main__":
    main()
