#!/usr/bin/env python3
"""
CLO Mapper - Simplified version for batch evaluation

Maps clothing classes to CLO values and calculates total CLO for clothing combinations.
"""

import os
import yaml
from typing import List, Dict, Tuple, Any, Optional
import numpy as np


def load_clo_values(yaml_file: str = None) -> Dict[str, Any]:
    """
    Load CLO values from a YAML file.
    
    Args:
        yaml_file: Path to the YAML file containing CLO values
        
    Returns:
        Dictionary containing CLO values and base CLO
    """
    if yaml_file is None:
        # Import config here to avoid circular imports
        from .config import config
        yaml_file = config.clo.values_file
    
    if not os.path.exists(yaml_file):
        # Try relative to detector directory
        detector_dir = os.path.dirname(os.path.abspath(__file__))
        alt_yaml_file = os.path.join(detector_dir, "configs/clo_values.yaml")
        if os.path.exists(alt_yaml_file):
            yaml_file = alt_yaml_file
            print(f"Using CLO values from detector directory: {yaml_file}")
        else:
            raise FileNotFoundError(f"CLO values file not found: {yaml_file} or {alt_yaml_file}")
    
    with open(yaml_file, 'r') as f:
        clo_data = yaml.safe_load(f)
    
    return clo_data


def get_clothing_clo_values(yaml_file: str = None) -> Dict[str, float]:
    """
    Returns a dictionary mapping clothing items to their CLO values.
    
    Args:
        yaml_file: Path to the YAML file containing CLO values
        
    Returns:
        Dictionary mapping clothing items to their CLO values
    """
    clo_data = load_clo_values(yaml_file)
    return clo_data.get('clo_values', {})


def get_base_clo_value(yaml_file: str = None) -> float:
    """
    Returns the base CLO value for a nude person.
    
    Args:
        yaml_file: Path to the YAML file containing CLO values
        
    Returns:
        Base CLO value
    """
    clo_data = load_clo_values(yaml_file)
    return clo_data.get('base_clo', 0.0)


def map_detections_to_clo(detections: List[Any], yaml_file: str = None, zone: str = "left") -> Tuple[List[Any], float]:
    """
    Convenience function that matches the original clo_processor signature.
    Creates a CLOMapper instance and processes detections.
    
    Args:
        detections: List of DetectionResult objects with class_name and confidence
        yaml_file: Path to the YAML file containing CLO values
        
    Returns:
        Tuple of (updated_detections, total_clo_value)
    """
    mapper = CLOMapper(yaml_file)
    return mapper.map_detections_to_clo(detections, zone=zone)


class CLOMapper:
    """Handles mapping of clothing items to CLO values."""
    
    def __init__(self, yaml_file: str = None):
        """Initialize CLO mapper with values from YAML file."""
        if yaml_file is None:
            # Import config here to avoid circular imports
            from .config import config
            yaml_file = config.clo.values_file
        
        self.yaml_file = yaml_file
        self.clo_data = self._load_clo_values()
        self.clo_mapping = self.clo_data.get('clo_values', {})
        self.base_clo = self.clo_data.get('base_clo', 0.0)
        self.min_upper_body_clo = self.clo_data.get('min_upper_body_clo', 0.15)  # Default undershirt value
        
        # Define clothing categories
        self.lower_body_items = {'pants', 'shorts', 'skirt'}
        self.upper_body_items = {'short sleeve top', 'long sleeve top', 'short sleeve outwear', 'long sleeve outwear', 'vest', 'sweater'}
        
        # Define mutually exclusive groups (items that shouldn't exist together)
        self.mutually_exclusive_groups = [
            # Upper body exclusions
            {'short sleeve top', 'long sleeve top'},  # Can't have both short and long sleeve tops
            {'short sleeve outwear', 'long sleeve outwear'},  # Can't have both short and long sleeve outwear
            {'sweater', 'long sleeve outwear'},
            # Lower body exclusions  
            {'pants', 'shorts', 'skirt'},  # Can't have multiple lower body items
            # Dress exclusions (dresses are complete outfits)
            {'short sleeve dress', 'long sleeve dress', 'vest dress', 'sling dress'},  # Can't have multiple dresses
        ]
    
    def _load_clo_values(self) -> Dict[str, Any]:
        """Load CLO values from YAML file."""
        yaml_file = self.yaml_file
        
        if not os.path.exists(yaml_file):
            # Try relative to detector directory
            detector_dir = os.path.dirname(os.path.abspath(__file__))
            alt_yaml_file = os.path.join(detector_dir, "configs/clo_values.yaml")
            if os.path.exists(alt_yaml_file):
                yaml_file = alt_yaml_file
                print(f"Using CLO values from detector directory: {yaml_file}")
            else:
                raise FileNotFoundError(f"CLO values file not found: {yaml_file} or {alt_yaml_file}")
        
        with open(yaml_file, 'r') as f:
            clo_data = yaml.safe_load(f)
        
        return clo_data
    
    def _resolve_mutually_exclusive_items(self, clothing_items_with_confidence: List[Tuple[str, float]]) -> List[str]:
        """
        Resolve mutually exclusive items by keeping the one with higher confidence.
        
        Args:
            clothing_items_with_confidence: List of (item_name, confidence) tuples
            
        Returns:
            List of resolved clothing items
        """
        # Convert to dict for easier lookup
        item_confidence = {item.lower().strip(): conf for item, conf in clothing_items_with_confidence}
        resolved_items = set()
        
        # Check each mutually exclusive group
        for exclusive_group in self.mutually_exclusive_groups:
            # Find items in this group that were detected
            detected_in_group = []
            for item in exclusive_group:
                if item in item_confidence:
                    detected_in_group.append((item, item_confidence[item]))
            
            # If multiple items detected in this group, keep only the highest confidence one
            if len(detected_in_group) > 1:
                # Sort by confidence (descending) and keep the first one
                detected_in_group.sort(key=lambda x: x[1], reverse=True)
                best_item = detected_in_group[0][0]
                resolved_items.add(best_item)
                
                # Log the resolution
                excluded_items = [item for item, _ in detected_in_group[1:]]
                print(f"Mutually exclusive items detected: {[item for item, _ in detected_in_group]}. "
                      f"Keeping '{best_item}' (conf: {detected_in_group[0][1]:.3f}), "
                      f"excluding: {excluded_items}")
            elif len(detected_in_group) == 1:
                # Only one item in this group, keep it
                resolved_items.add(detected_in_group[0][0])
        
        # Add items that are not in any mutually exclusive group
        for item in item_confidence:
            # Check if this item is in any exclusive group
            in_exclusive_group = any(item in group for group in self.mutually_exclusive_groups)
            if not in_exclusive_group:
                resolved_items.add(item)
        
        return list(resolved_items)
    
    def map_clothing_list_to_clo(self, clothing_items: List[str], confidences: List[float] = None) -> float:
        """
        Map a list of clothing items to total CLO value.
        
        Args:
            clothing_items: List of clothing class names
            confidences: Optional list of confidence scores for each item
            
        Returns:
            Total CLO value for the clothing combination
        """
        if not clothing_items:
            # If no clothing detected, return base CLO + default pants + minimum upper body
            return self.base_clo + self.clo_mapping.get('pants', 0.15) + self.min_upper_body_clo
        
        # Handle mutually exclusive items if confidences are provided
        if confidences and len(confidences) == len(clothing_items):
            clothing_with_conf = list(zip(clothing_items, confidences))
            resolved_items = self._resolve_mutually_exclusive_items(clothing_with_conf)
        else:
            # No confidences provided, use items as-is (but warn about potential conflicts)
            resolved_items = [item.lower().strip() for item in clothing_items]
            self._warn_about_conflicts(resolved_items)
        
        total_clo = self.base_clo
        found_lower_body = False
        found_upper_body = False
        
        for item in resolved_items:
            # Convert to lowercase for case-insensitive matching
            item_lower = item.lower().strip()
            
            # Check if this is a lower body item
            if item_lower in self.lower_body_items:
                found_lower_body = True
            
            # Check if this is an upper body item
            if item_lower in self.upper_body_items:
                found_upper_body = True
            
            # Add CLO value if item is in mapping
            if item_lower in self.clo_mapping:
                total_clo += self.clo_mapping[item_lower]
            else:
                # Unknown item, assign 0 CLO but log it
                print(f"Warning: Unknown clothing item '{item}' - assigning 0 CLO")
        
        # If no lower body item detected, add default pants CLO
        if not found_lower_body:
            pants_clo = self.clo_mapping.get('pants', 0.15)
            total_clo += pants_clo
            print(f"No lower body item detected, adding default pants CLO value: {pants_clo}")
        
        # If no upper body item detected, add minimum upper body CLO (like undershirt)
        if not found_upper_body:
            total_clo += self.min_upper_body_clo
            print(f"No upper body item detected, adding minimum upper body CLO value: {self.min_upper_body_clo}")
        
        return total_clo
    
    def _warn_about_conflicts(self, clothing_items: List[str]) -> None:
        """Warn about potential mutually exclusive items when no confidences are provided."""
        for exclusive_group in self.mutually_exclusive_groups:
            detected_in_group = [item for item in clothing_items if item in exclusive_group]
            if len(detected_in_group) > 1:
                print(f"Warning: Mutually exclusive items detected without confidence scores: {detected_in_group}. "
                      f"Consider providing confidence scores for proper resolution.")
    
    def get_item_clo_value(self, item: str) -> float:
        """Get CLO value for a single clothing item."""
        item_lower = item.lower().strip()
        return self.clo_mapping.get(item_lower, 0.0)
    
    def get_available_classes(self) -> List[str]:
        """Get list of all available clothing classes."""
        return list(self.clo_mapping.keys())

    def map_detections_to_clo(self, detections: List[Any], zone: str = "left") -> Tuple[List[Any], float]:
        """
        Maps detected clothing items to their CLO values and calculates total CLO.
        Handles mutually exclusive items and ensures minimum upper body CLO.
        
        Args:
            detections: List of DetectionResult objects with class_name and confidence
            
        Returns:
            Tuple of (updated_detections, total_clo_value)
        """
        if not detections:
            # If no clothing detected, return base CLO + default pants + minimum upper body
            return [], self.base_clo + self.clo_mapping.get('pants', 0.15) + self.min_upper_body_clo
        
        # Extract clothing items and confidences
        clothing_items = []
        confidences = []
        for detection in detections:
            clothing_items.append(detection["class_name"])
            confidences.append(detection.get("confidence", 1.0))  # Default confidence if not provided
        
        # Resolve mutually exclusive items
        resolved_items = self._resolve_mutually_exclusive_items(list(zip(clothing_items, confidences)))
        
        # Filter detections to keep only resolved items
        filtered_detections = []
        total_clo = self.base_clo
        found_lower_body = False
        found_upper_body = False
        
        for detection in detections:
            class_name_lower = detection["class_name"].lower()
            
            # Keep only resolved items
            if class_name_lower in resolved_items:
                # Check categories
                if class_name_lower in self.lower_body_items:
                    found_lower_body = True
                if class_name_lower in self.upper_body_items:
                    found_upper_body = True
                
                # Assign CLO value
                if class_name_lower in self.clo_mapping:
                    detection["clo_value"] = self.clo_mapping[class_name_lower]
                    total_clo += detection["clo_value"]
                else:
                    detection["clo_value"] = 0.0
                
                # Assign zone
                detection["zone"] = zone
                filtered_detections.append(detection)
        
        # Add default lower body if needed
        if not found_lower_body and 'pants' in self.clo_mapping:
            pants_clo = self.clo_mapping['pants']
            total_clo += pants_clo
            print(f"No lower body item detected, adding default pants CLO value: {pants_clo}")
        
        # Add minimum upper body if needed
        if not found_upper_body:
            total_clo += self.min_upper_body_clo
            print(f"No upper body item detected, adding minimum upper body CLO value: {self.min_upper_body_clo}")
        
        return filtered_detections, total_clo


class CLOEvaluator:
    """Evaluates CLO prediction performance."""
    
    def __init__(self):
        pass
    
    def calculate_clo_metrics(self, true_clo_values: List[float], pred_clo_values: List[float]) -> Dict[str, float]:
        """
        Calculate CLO-based evaluation metrics.
        
        Args:
            true_clo_values: Ground truth CLO values
            pred_clo_values: Predicted CLO values
            
        Returns:
            Dictionary of CLO metrics
        """
        if len(true_clo_values) != len(pred_clo_values):
            raise ValueError("True and predicted CLO value lists must have same length")
        
        if not true_clo_values:
            return {}
        
        true_clo = np.array(true_clo_values)
        pred_clo = np.array(pred_clo_values)
        
        # Calculate metrics
        mae = np.mean(np.abs(true_clo - pred_clo))
        rmse = np.sqrt(np.mean((true_clo - pred_clo) ** 2))
        
        # Correlation coefficient
        correlation = np.corrcoef(true_clo, pred_clo)[0, 1] if len(true_clo) > 1 else 0.0
        
        # Mean absolute percentage error (handle division by zero)
        mape = np.mean(np.abs((true_clo - pred_clo) / np.maximum(true_clo, 1e-8))) * 100
        
        # R-squared
        ss_res = np.sum((true_clo - pred_clo) ** 2)
        ss_tot = np.sum((true_clo - np.mean(true_clo)) ** 2)
        r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
        
        # Additional statistics
        mean_true = np.mean(true_clo)
        mean_pred = np.mean(pred_clo)
        std_true = np.std(true_clo)
        std_pred = np.std(pred_clo)
        
        # Bias (systematic error)
        bias = np.mean(pred_clo - true_clo)
        
        return {
            'mae': float(mae),
            'rmse': float(rmse),
            'correlation': float(correlation) if not np.isnan(correlation) else 0.0,
            'mape': float(mape),
            'r_squared': float(r_squared),
            'bias': float(bias),
            'mean_true_clo': float(mean_true),
            'mean_pred_clo': float(mean_pred),
            'std_true_clo': float(std_true),
            'std_pred_clo': float(std_pred),
            'min_true_clo': float(np.min(true_clo)),
            'max_true_clo': float(np.max(true_clo)),
            'min_pred_clo': float(np.min(pred_clo)),
            'max_pred_clo': float(np.max(pred_clo))
        }
    
    def calculate_clo_distribution_metrics(self, true_clo_values: List[float], pred_clo_values: List[float]) -> Dict[str, Any]:
        """Calculate distribution-based CLO metrics."""
        true_clo = np.array(true_clo_values)
        pred_clo = np.array(pred_clo_values)
        
        # Define CLO ranges for analysis
        clo_ranges = [
            (0.0, 0.5, 'Very Light'),
            (0.5, 1.0, 'Light'),
            (1.0, 1.5, 'Medium'),
            (1.5, 2.0, 'Heavy'),
            (2.0, float('inf'), 'Very Heavy')
        ]
        
        range_analysis = {}
        for min_clo, max_clo, range_name in clo_ranges:
            # Count samples in this range for true and predicted
            true_in_range = np.sum((true_clo >= min_clo) & (true_clo < max_clo))
            pred_in_range = np.sum((pred_clo >= min_clo) & (pred_clo < max_clo))
            
            range_analysis[range_name] = {
                'true_count': int(true_in_range),
                'pred_count': int(pred_in_range),
                'true_percentage': float(true_in_range / len(true_clo) * 100),
                'pred_percentage': float(pred_in_range / len(pred_clo) * 100)
            }
        
        return {
            'clo_range_analysis': range_analysis,
            'total_samples': len(true_clo_values)
        }
