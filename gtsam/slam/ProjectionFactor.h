/* ----------------------------------------------------------------------------

 * GTSAM Copyright 2010, Georgia Tech Research Corporation,
 * Atlanta, Georgia 30332-0415
 * All Rights Reserved
 * Authors: Frank Dellaert, et al. (see THANKS for the full author list)

 * See LICENSE for the license information

 * -------------------------------------------------------------------------- */

/**
 * @file ProjectionFactor.h
 * @brief Reprojection of a LANDMARK to a 2D point.
 * @author Chris Beall
 * @author Richard Roberts
 * @author Frank Dellaert
 * @author Alex Cunningham
 */

#pragma once

#include <gtsam/linear/FixedJacobianFactor.h>
#include <gtsam/nonlinear/NonlinearFactor.h>
#include <gtsam/nonlinear/NoiseModelFactorN.h>
#include <gtsam/geometry/CalibratedCamera.h>
#include <gtsam/geometry/PinholeCamera.h>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/geometry/Point3.h>
#include <gtsam/geometry/Cal3_S2.h>
#include <optional>

namespace gtsam {

  /**
   * Non-linear factor for a constraint derived from a 2D measurement. 
   * The calibration is known here.
   * The main building block for visual SLAM.
   * @ingroup slam
   */
  template <class POSE = Pose3, class LANDMARK = Point3,
            class CALIBRATION = Cal3_S2>
  class GenericProjectionFactor
      : public NoiseModelFactorT<Vector2, POSE, LANDMARK> {
  protected:

    // Keep a copy of measurement and calibration for I/O
    Point2 measured_;                    ///< 2D measurement
    std::shared_ptr<CALIBRATION> K_;  ///< shared pointer to calibration object
    std::optional<POSE> body_P_sensor_; ///< The pose of the sensor in the body frame

    // verbosity handling for Cheirality Exceptions
    bool throwCheirality_; ///< If true, rethrows Cheirality exceptions (default: false)
    bool verboseCheirality_; ///< If true, prints text for Cheirality exceptions (default: false)

  public:

    /// shorthand for base class type
    typedef NoiseModelFactorT<Vector2, POSE, LANDMARK> Base;

    // Provide access to the Matrix& version of evaluateError:
    using Base::evaluateError;

    /// shorthand for this class
    typedef GenericProjectionFactor<POSE, LANDMARK, CALIBRATION> This;

    /// shorthand for a smart pointer to a factor
    typedef std::shared_ptr<This> shared_ptr;

    /// Default constructor
    GenericProjectionFactor() :
        measured_(0, 0), throwCheirality_(false), verboseCheirality_(false) {
    }

    /**
     * Constructor
     * TODO: Mark argument order standard (keys, measurement, parameters)
     * @param measured is the 2 dimensional location of point in image (the measurement)
     * @param model is the standard deviation
     * @param poseKey is the index of the camera
     * @param pointKey is the index of the landmark
     * @param K shared pointer to the constant calibration
     * @param body_P_sensor is the transform from body to sensor frame (default identity)
     */
    GenericProjectionFactor(const Point2& measured, const SharedNoiseModel& model,
        Key poseKey, Key pointKey, const std::shared_ptr<CALIBRATION>& K,
        std::optional<POSE> body_P_sensor = {}) :
          Base(model, poseKey, pointKey), measured_(measured), K_(K), body_P_sensor_(body_P_sensor),
          throwCheirality_(false), verboseCheirality_(false) {}

    /**
     * Constructor with exception-handling flags
     * TODO: Mark argument order standard (keys, measurement, parameters)
     * @param measured is the 2 dimensional location of point in image (the measurement)
     * @param model is the standard deviation
     * @param poseKey is the index of the camera
     * @param pointKey is the index of the landmark
     * @param K shared pointer to the constant calibration
     * @param throwCheirality determines whether Cheirality exceptions are rethrown
     * @param verboseCheirality determines whether exceptions are printed for Cheirality
     * @param body_P_sensor is the transform from body to sensor frame  (default identity)
     */
    GenericProjectionFactor(const Point2& measured, const SharedNoiseModel& model,
        Key poseKey, Key pointKey, const std::shared_ptr<CALIBRATION>& K,
        bool throwCheirality, bool verboseCheirality,
        std::optional<POSE> body_P_sensor = {}) :
          Base(model, poseKey, pointKey), measured_(measured), K_(K), body_P_sensor_(body_P_sensor),
          throwCheirality_(throwCheirality), verboseCheirality_(verboseCheirality) {}

    /** Virtual destructor */
    ~GenericProjectionFactor() override {}

    /// @return a deep copy of this factor
    gtsam::NonlinearFactor::shared_ptr clone() const override {
      return std::static_pointer_cast<gtsam::NonlinearFactor>(
          gtsam::NonlinearFactor::shared_ptr(new This(*this))); }

    /**
     * print
     * @param s optional string naming the factor
     * @param keyFormatter optional formatter useful for printing Symbols
     */
    void print(const std::string& s = "", const KeyFormatter& keyFormatter = DefaultKeyFormatter) const override {
      std::cout << s << "GenericProjectionFactor, z = ";
      traits<Point2>::Print(measured_);
      if(this->body_P_sensor_)
        this->body_P_sensor_->print("  sensor pose in body frame: ");
      Base::print("", keyFormatter);
    }

    /// equals
    bool equals(const NonlinearFactor& p, double tol = 1e-9) const override {
      const This *e = dynamic_cast<const This*>(&p);
      return e
          && Base::equals(p, tol)
          && traits<Point2>::Equals(this->measured_, e->measured_, tol)
          && this->K_->equals(*e->K_, tol)
          && ((!body_P_sensor_ && !e->body_P_sensor_) || (body_P_sensor_ && e->body_P_sensor_ && body_P_sensor_->equals(*e->body_P_sensor_)));
    }

    /// Evaluate error h(x)-z and optionally derivatives
    Vector2 evaluateError(const Pose3& pose, const Point3& point,
                          OptionalMatrixType H1,
                          OptionalMatrixType H2) const override {
      try {
        if(body_P_sensor_) {
          if(H1) {
            gtsam::Matrix H0;
            PinholeCamera<CALIBRATION> camera(pose.compose(*body_P_sensor_, H0), *K_);
            Point2 reprojectionError(camera.project(point, H1, H2, {}) - measured_);
            *H1 = *H1 * H0;
            return reprojectionError;
          } else {
            PinholeCamera<CALIBRATION> camera(pose.compose(*body_P_sensor_), *K_);
            return camera.project(point, H1, H2, {}) - measured_;
          }
        } else {
          PinholeCamera<CALIBRATION> camera(pose, *K_);
          return camera.project(point, H1, H2, {}) - measured_;
        }
      } catch( CheiralityException& e) {
        if (H1) *H1 = Matrix::Zero(2,6);
        if (H2) *H2 = Matrix::Zero(2,3);
        if (verboseCheirality_)
          std::cout << e.what() << ": Landmark "<< DefaultKeyFormatter(this->key2()) <<
              " moved behind camera " << DefaultKeyFormatter(this->key1()) << std::endl;
        if (throwCheirality_)
          throw CheiralityException(this->key2());
      }
      return Vector2::Constant(2.0 * K_->fx());
    }

    /** return the measurement */
    const Point2& measured() const {
      return measured_;
    }

    /** return the calibration object */
    const std::shared_ptr<CALIBRATION> calibration() const {
      return K_;
    }

    /** return the (optional) sensor pose with respect to the vehicle frame */
    const std::optional<POSE>& body_P_sensor() const {
      return body_P_sensor_;
    }

    /** return verbosity */
    inline bool verboseCheirality() const { return verboseCheirality_; }

    /** return flag for throwing cheirality exceptions */
    inline bool throwCheirality() const { return throwCheirality_; }

  private:

#if GTSAM_ENABLE_BOOST_SERIALIZATION    ///
    /// Serialization function
    friend class boost::serialization::access;
    template<class ARCHIVE>
    void serialize(ARCHIVE & ar, const unsigned int /*version*/) {
      ar & BOOST_SERIALIZATION_BASE_OBJECT_NVP(Base);
      ar & BOOST_SERIALIZATION_NVP(measured_);
      ar & BOOST_SERIALIZATION_NVP(K_);
      ar & BOOST_SERIALIZATION_NVP(body_P_sensor_);
      ar & BOOST_SERIALIZATION_NVP(throwCheirality_);
      ar & BOOST_SERIALIZATION_NVP(verboseCheirality_);
    }
#endif
};

  /// traits
  template<class POSE, class LANDMARK, class CALIBRATION>
  struct traits<GenericProjectionFactor<POSE, LANDMARK, CALIBRATION> > :
      public Testable<GenericProjectionFactor<POSE, LANDMARK, CALIBRATION> > {
  };


/**
 * Projection factor with free pose and calibration only; landmarks are fixed.
 * 
 * This is for camera calibration, using the typical "chessboard" target, which
 * is modeled with a fixed array of landmarks, and a variable camera pose.
 */
template <class CALIBRATION>
class GenericProjectionFactor2
    : public NoiseModelFactorT<Vector2, Pose3, CALIBRATION> {

  GTSAM_CONCEPT_MANIFOLD_TYPE(CALIBRATION)
  static const int DimK = FixedDimension<CALIBRATION>::value;

 protected:
  Point3 landmark_;  ///< the 3D landmark
  Point2 measured_;  ///< the 2D measurement
  bool verboseCheirality_; ///< If true, prints text for Cheirality exceptions (default: false)


 public:
  typedef GenericProjectionFactor2<CALIBRATION> This;
  typedef NoiseModelFactorT<Vector2, Pose3, CALIBRATION> Base;
  typedef std::shared_ptr<This> shared_ptr;


  /**
   * @param poseKey           index of the camera
   * @param calibKey          index of the calibration
   * @param landmark          3-dimensional point in space
   * @param measured          2-dimensional measurement of point in image
   * @param model             standard deviation of the measurements
   * @param verboseCheirality determines whether exceptions are printed for Cheirality
   */
  GenericProjectionFactor2(
    Key poseKey,
    Key calibKey,
    const Point3& landmark,
    const Point2& measured,
    const SharedNoiseModel& model,
    bool verboseCheirality = false)
      : Base(model, poseKey, calibKey),
      landmark_(landmark),
      measured_(measured),
      verboseCheirality_(verboseCheirality) {}

  GenericProjectionFactor2()
      : landmark_(0.0, 0.0, 0.0),
      measured_(0.0, 0.0),
      verboseCheirality_(false) {}

  ~GenericProjectionFactor2() override {}

  /// @return a deep copy of this factor
  gtsam::NonlinearFactor::shared_ptr clone() const override {
    return std::static_pointer_cast<gtsam::NonlinearFactor>(
        gtsam::NonlinearFactor::shared_ptr(new This(*this)));
  }

  /**
   * @param s optional string naming the factor
   * @param keyFormatter optional formatter useful for printing Symbols
   */
  void print(
      const std::string& s = "GenericProjectionFactor2",
      const KeyFormatter& keyFormatter = DefaultKeyFormatter) const override {
    std::cout << s << ", z = ";
    Base::print(s, keyFormatter);
    traits<Point2>::Print(measured_);
    traits<Point3>::Print(landmark_);
  }
      
  bool equals(const NonlinearFactor& p, double tol = 1e-9) const override {
    const This* e = dynamic_cast<const This*>(&p);
    return e && Base::equals(p, tol) &&
           traits<Point3>::Equals(this->landmark_, e->landmark_, tol) &&
           traits<Point2>::Equals(this->measured_, e->measured_, tol);
  }

  /** h(x)-z */
  Vector2 evaluateError(const Pose3& pose3,
                        const CALIBRATION& calib,
                        OptionalMatrixType Dpose,
                        OptionalMatrixType Dcal) const override {
    try {
      PinholeCamera<CALIBRATION> camera(pose3, calib);
      return camera.project(landmark_, Dpose, {}, Dcal) - measured_;
    } catch (CheiralityException& e) {
      if (Dpose) *Dpose = Matrix::Zero(2, 6);
      if (Dcal) *Dcal = Matrix::Zero(2, DimK);
      if (verboseCheirality_)
        std::cout << e.what() << ": Landmark: "
                << landmark_ << " is behind camera: "
                << pose3 << " for camera key: "
                << DefaultKeyFormatter(this->key1())
                << std::endl;
    }
    // return a large error
    return Vector2::Constant(2.0 * calib.fx());
  }

  inline const Point3 landmark() const { return landmark_; }

  inline const Point2 measured() const { return measured_; }

 private:
#if GTSAM_ENABLE_BOOST_SERIALIZATION
  friend class boost::serialization::access;
  template <class Archive>
  void serialize(Archive& ar, const unsigned int /*version*/) {
    // NoiseModelFactor2 instead of NoiseModelFactorN for backward compatibility
    ar & boost::serialization::make_nvp(
        "NoiseModelFactor2", boost::serialization::base_object<Base>(*this));
    ar & BOOST_SERIALIZATION_NVP(measured_)
    ar & BOOST_SERIALIZATION_NVP(landmark_);
  }
#endif
};
template <class CALIBRATION>
struct traits<GenericProjectionFactor2<CALIBRATION>>
    : Testable<GenericProjectionFactor2<CALIBRATION>> {};


/**
 * Projection factor with free pose only; landmarks and calibration are fixed.
 * 
 * Also called "Resectioning".
 * 
 * This is to measure the camera body transform, or for 3d localization.
 */
template <class CALIBRATION>
class GenericProjectionFactor3
    : public NoiseModelFactorT<Vector2, Pose3> {

 protected:
  Point3 landmark_;  ///< the 3D landmark
  Point2 measured_;  ///< the 2D measurement
  Pose3 bTc_; // "body to camera": camera offset to robot pose
  std::shared_ptr<CALIBRATION> K_;  ///< shared pointer to calibration object
  bool verboseCheirality_; ///< If true, prints text for Cheirality exceptions (default: false)


 public:
  typedef GenericProjectionFactor3<CALIBRATION> This;
  typedef NoiseModelFactorT<Vector2, Pose3> Base; 
  typedef std::shared_ptr<This> shared_ptr;


  /**
   * @param poseKey           index of the camera
   * @param landmark          3-dimensional point in space
   * @param measured          2-dimensional measurement of point in image
   * @param bTc               "body to camera": constant camera offset from pose
   * @param K                 shared pointer to the constant calibration
   * @param model             standard deviation of the measurements
   * @param verboseCheirality determines whether exceptions are printed for Cheirality
   */
  GenericProjectionFactor3(
    Key poseKey,
    const Point3& landmark,
    const Point2& measured,
    const Pose3& bTc,
    const std::shared_ptr<CALIBRATION>& K,
    const SharedNoiseModel& model,
    bool verboseCheirality = false)
      : Base(model, poseKey),
      landmark_(landmark),
      measured_(measured),
      bTc_(bTc),
      K_(K),
      verboseCheirality_(verboseCheirality) {}

  GenericProjectionFactor3()
      : landmark_(0.0, 0.0, 0.0),
      measured_(0.0, 0.0),
      verboseCheirality_(false) {}  ///< default constructor

  ~GenericProjectionFactor3() override {}  ///< destructor

  /// @return a deep copy of this factor
  gtsam::NonlinearFactor::shared_ptr clone() const override {
    return std::static_pointer_cast<gtsam::NonlinearFactor>(
        gtsam::NonlinearFactor::shared_ptr(new This(*this)));
  }

  /**
   * @param s optional string naming the factor
   * @param keyFormatter optional formatter useful for printing Symbols
   */
  void print(
      const std::string& s = "GenericProjectionFactor3",
      const KeyFormatter& keyFormatter = DefaultKeyFormatter) const override {
    std::cout << s << ", z = ";
    Base::print(s, keyFormatter);
    traits<Point2>::Print(measured_);
    traits<Point3>::Print(landmark_);
    traits<Pose3>::Print(bTc_);
  }
      
  bool equals(const NonlinearFactor& p, double tol = 1e-9) const override {
    const This* e = dynamic_cast<const This*>(&p);
    return e && Base::equals(p, tol) &&
           traits<Point3>::Equals(this->landmark_, e->landmark_, tol) &&
           traits<Point2>::Equals(this->measured_, e->measured_, tol) &&
           traits<Pose3>::Equals(this->bTc_, e->bTc_, tol) &&
           this->K_->equals(*e->K_, tol);
  }

  /** h(x)-z */
  Vector2 evaluateError(const Pose3& wTb, OptionalMatrixType HwTb) const override {
    try {
      Matrix66 H0;
      Pose3 wTc = wTb.compose(bTc_, HwTb ? &H0 : nullptr);
      PinholeCamera<CALIBRATION> camera(wTc, *K_);
      if (HwTb) {
        Matrix26 H1;
        Point2 result = camera.project(landmark_, H1, {}, {}) - measured_;
        *HwTb = H1 * H0;
        return result;
      } else {
        return camera.project(landmark_, {}, {}, {}) - measured_;
      }

    } catch (CheiralityException& e) {
      if (HwTb) *HwTb = Matrix::Zero(2, 6);
      if (verboseCheirality_)
        std::cout << e.what()
                << ": landmark: " << landmark_
                << " is behind body: " << wTb
                << " for offset: " << bTc_
                << " for key: "<< DefaultKeyFormatter(this->key1())
                << std::endl;
    }
    // return a large error
    return Vector2::Constant(2.0 * K_->fx());
  }

  inline const Point3 landmark() const { return landmark_; }

  inline const Point2 measured() const { return measured_; }

 private:
#if GTSAM_ENABLE_BOOST_SERIALIZATION
  friend class boost::serialization::access;
  template <class Archive>
  void serialize(Archive& ar, const unsigned int /*version*/) {
    // NoiseModelFactor2 instead of NoiseModelFactorN for backward compatibility
    ar & boost::serialization::make_nvp(
        "NoiseModelFactor2", boost::serialization::base_object<Base>(*this));
    ar & BOOST_SERIALIZATION_NVP(measured_)
    ar & BOOST_SERIALIZATION_NVP(landmark_);
  }
#endif
};
template <class CALIBRATION>
struct traits<GenericProjectionFactor3<CALIBRATION>>
    : Testable<GenericProjectionFactor3<CALIBRATION>> {};


/**
 * Projection factor with free pose only, using CalibratedCamera.
 * 
 * Landmarks and calibration are fixed.
 * 
 * Also called "Resectioning".
 * 
 * This is to measure the camera body transform, or for fast 3d localization.
 */
class GenericProjectionFactor4
    : public NoiseModelFactorT<Vector2, Pose3> {

 protected:
  Point3 landmark_;  ///< the 3D landmark
  Point2 measured_;  ///< the 2D measurement
  Pose3 bTc_; // "body to camera": camera offset to robot pose
  bool verboseCheirality_; ///< If true, prints text for Cheirality exceptions (default: false)


 public:
  typedef GenericProjectionFactor4 This;
  typedef NoiseModelFactorT<Vector2, Pose3> Base; 
  typedef std::shared_ptr<This> shared_ptr;


  /**
   * @param poseKey           index of the camera
   * @param landmark          3-dimensional point in space
   * @param measured          2-dimensional measurement of point in image
   * @param bTc               "body to camera": constant camera offset from pose
   * @param model             standard deviation of the measurements
   * @param verboseCheirality determines whether exceptions are printed for Cheirality
   */
  GenericProjectionFactor4(
    Key poseKey,
    const Point3& landmark,
    const Point2& measured,
    const Pose3& bTc,
    const SharedNoiseModel& model,
    bool verboseCheirality = false)
      : Base(model, poseKey),
      landmark_(landmark),
      measured_(measured),
      bTc_(bTc),
      verboseCheirality_(verboseCheirality) {}

  GenericProjectionFactor4()
      : landmark_(0.0, 0.0, 0.0),
      measured_(0.0, 0.0),
      verboseCheirality_(false) {}  ///< default constructor

  ~GenericProjectionFactor4() override {}  ///< destructor

  /// @return a deep copy of this factor
  gtsam::NonlinearFactor::shared_ptr clone() const override {
    return std::static_pointer_cast<gtsam::NonlinearFactor>(
        gtsam::NonlinearFactor::shared_ptr(new This(*this)));
  }

  /**
   * @param s optional string naming the factor
   * @param keyFormatter optional formatter useful for printing Symbols
   */
  void print(
      const std::string& s = "GenericProjectionFactor4",
      const KeyFormatter& keyFormatter = DefaultKeyFormatter) const override {
    std::cout << s << ", z = ";
    Base::print(s, keyFormatter);
    traits<Point2>::Print(measured_);
    traits<Point3>::Print(landmark_);
    traits<Pose3>::Print(bTc_);
  }
      
  bool equals(const NonlinearFactor& p, double tol = 1e-9) const override {
    const This* e = dynamic_cast<const This*>(&p);
    return e && Base::equals(p, tol) &&
           traits<Point3>::Equals(this->landmark_, e->landmark_, tol) &&
           traits<Point2>::Equals(this->measured_, e->measured_, tol) &&
           traits<Pose3>::Equals(this->bTc_, e->bTc_, tol);
  }

  /**
   * h(x)-z
   * 
   * @param wTb  world to body pose
   * @param HwTb jacobian of measurement to wTb, 2x6
  */
  Vector2 evaluateError(const Pose3& wTb, OptionalMatrixType HwTb) const override {
    try {
      if (HwTb) {
        Matrix66 H0;
        Pose3 wTc = wTb.compose(bTc_, &H0);
        Matrix26 Dpose;
        Point2 result = CalibratedCamera(wTc).project(landmark_, Dpose, {}) - measured_;
        *HwTb = Dpose * H0;
        return result;
      } else {
        Pose3 wTc = wTb.compose(bTc_, {});
        return CalibratedCamera(wTc).project(landmark_, {}, {}) - measured_;
      }
    } catch (CheiralityException& e) {
      if (HwTb) *HwTb = Matrix::Zero(2, 6);
      if (verboseCheirality_)
        std::cout << e.what()
                << ": landmark: " << landmark_
                << " is behind body: " << wTb
                << " for offset: " << bTc_
                << " for key: "<< DefaultKeyFormatter(this->key1())
                << std::endl;
    }
    // return a large error
    return Vector2::Constant(-3.0);
  }

  inline const Point3 landmark() const { return landmark_; }

  inline const Point2 measured() const { return measured_; }
};
template <>
struct traits<GenericProjectionFactor4>
    : Testable<GenericProjectionFactor4> {};

    
/**
 * Projection factor with two free poses, using CalibratedCamera.
 * 
 * Landmarks and calibration are fixed.
 * 
 * Interpolates between the two poses, using alpha [0,1].
 * 
 * Also called "Resectioning".
 * 
 * This is to measure the camera body transform, or for fast 3d localization,
 * using a rolling-shutter camera.
 */
class GenericProjectionFactor5
    : public NoiseModelFactorT<Vector2, Pose3, Pose3> {

 protected:
  double alpha_; ///< interpolation parameter [0, 1]
  Point3 landmark_;  ///< the 3D landmark
  Point2 measured_;  ///< the 2D measurement
  Pose3 bTc_; // "body to camera": camera offset to robot pose
  bool verboseCheirality_; ///< If true, prints text for Cheirality exceptions (default: false)


 public:
  typedef GenericProjectionFactor5 This;
  typedef NoiseModelFactorT<Vector2, Pose3, Pose3> Base; 
  typedef std::shared_ptr<This> shared_ptr;


  /**
   * @param poseKey_a         index of the first camera
   * @param poseKey_b         index of the second camera
   * @param landmark          3-dimensional point in space
   * @param measured          2-dimensional measurement of point in image
   * @param bTc               "body to camera": constant camera offset from pose
   * @param model             standard deviation of the measurements
   * @param verboseCheirality determines whether exceptions are printed for Cheirality
   */
  GenericProjectionFactor5(
    Key poseKey_a,
    Key poseKey_b,
    double alpha,
    const Point3& landmark,
    const Point2& measured,
    const Pose3& bTc,
    const SharedNoiseModel& model,
    bool verboseCheirality = false)
      : Base(model, poseKey_a, poseKey_b),
      alpha_(alpha),
      landmark_(landmark),
      measured_(measured),
      bTc_(bTc),
      verboseCheirality_(verboseCheirality) {}

  GenericProjectionFactor5()
      : landmark_(0.0, 0.0, 0.0),
      measured_(0.0, 0.0),
      verboseCheirality_(false) {}  ///< default constructor

  ~GenericProjectionFactor5() override {}  ///< destructor

  /// @return a deep copy of this factor
  gtsam::NonlinearFactor::shared_ptr clone() const override {
    return std::static_pointer_cast<gtsam::NonlinearFactor>(
        gtsam::NonlinearFactor::shared_ptr(new This(*this)));
  }

  /**
   * @param s optional string naming the factor
   * @param keyFormatter optional formatter useful for printing Symbols
   */
  void print(
      const std::string& s = "GenericProjectionFactor5",
      const KeyFormatter& keyFormatter = DefaultKeyFormatter) const override {
    std::cout << s << ", z = ";
    Base::print(s, keyFormatter);
    std::cout << "alpha = " + std::to_string(alpha_) << std::endl;
    traits<Point2>::Print(measured_);
    traits<Point3>::Print(landmark_);
    traits<Pose3>::Print(bTc_);
  }
      
  bool equals(const NonlinearFactor& p, double tol = 1e-9) const override {
    const This* e = dynamic_cast<const This*>(&p);
    return e && Base::equals(p, tol) &&
           this->alpha_ == e->alpha_ &&
           traits<Point3>::Equals(this->landmark_, e->landmark_, tol) &&
           traits<Point2>::Equals(this->measured_, e->measured_, tol) &&
           traits<Pose3>::Equals(this->bTc_, e->bTc_, tol);
  }

  /**
   * h(x)-z
   * 
   * @param wTb  world to body pose
   * @param HwTb jacobian of measurement to wTb, 2x6
  */
  Vector2 evaluateError(const Pose3& wTb_a, const Pose3& wTb_b,
    OptionalMatrixType HwTb_a, OptionalMatrixType HwTb_b) const override {
    try {
      Matrix66 Hi_a;
      Matrix66 Hi_b;
      Pose3 wTb = interpolate<Pose3>(wTb_a, wTb_b, alpha_, Hi_a, Hi_b);
      if (HwTb_a || HwTb_b) {
        Matrix66 HbTc;
        Pose3 wTc = wTb.compose(bTc_, &HbTc);
        Matrix26 Dpose;
        Point2 result = CalibratedCamera(wTc).project(landmark_, Dpose, {}) - measured_;
        if (HwTb_a) *HwTb_a = Dpose * HbTc * Hi_a;
        if (HwTb_b) *HwTb_b = Dpose * HbTc * Hi_b;
        return result;
      } else {
        Pose3 wTc = wTb.compose(bTc_, {});
        return CalibratedCamera(wTc).project(landmark_, {}, {}) - measured_;
      }
    } catch (CheiralityException& e) {
      if (HwTb_a) *HwTb_a = Matrix::Zero(2, 6);
      if (HwTb_b) *HwTb_b = Matrix::Zero(2, 6);
      if (verboseCheirality_)
        std::cout << e.what()
                << ": landmark: " << landmark_
                << " is behind body a: " << wTb_a
                << " and body b: " << wTb_b
                << " for alpha: " << std::to_string(alpha_)                
                << " for offset: " << bTc_
                << " for key a: "<< DefaultKeyFormatter(this->key1())
                << " for key b: "<< DefaultKeyFormatter(this->key2())
                << std::endl;
    }
    // return a large error
    return Vector2::Constant(-3.0);
  }

  inline const Point3 landmark() const { return landmark_; }

  inline const Point2 measured() const { return measured_; }
};
template <>
struct traits<GenericProjectionFactor5>
    : Testable<GenericProjectionFactor5> {};

} // \ namespace gtsam
